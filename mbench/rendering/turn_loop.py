from collections.abc import Set

from mbench.config import BrokerSettings
from mbench.core.llm_client.client import LlmClient, LlmRequest
from mbench.core.regeneration_log import Level, Outcome, Retry, Stage
from mbench.packs.spec import LoadedPack
from mbench.rendering.broker import RenderingFailure
from mbench.rendering.broker_view import SessionView, broker_view
from mbench.rendering.checks import (
    AcceptedTurn,
    Rejection,
    check_turn,
    named_after,
)
from mbench.rendering.dialogue_twin import session_text
from mbench.rendering.personas import session_personas
from mbench.rendering.planner import PlannedTurn, plan_session
from mbench.rendering.prompt import SaidTurn, TurnRequests
from mbench.rendering.renderer import (
    Rendered,
    RenderFailed,
    Rendering,
    RenderInput,
)


class Broker:
    """The renderer: each session planned, then said one turn per call."""

    def __init__(self, settings: BrokerSettings) -> None:
        """Bind the model, provider, sampling and counts, and load the texts."""

        self._settings = settings
        self._requests = TurnRequests(settings)

    def __call__(self, input: RenderInput, client: LlmClient) -> Rendering:
        """The task's sessions in order, or its failure at the first to fail."""

        log = input.merged_log
        sessions: list[str] = []
        retries: list[Retry] = []
        models: set[str] = set()
        # The view lists the sessions in index order, as the table sorts.
        for index, session in zip(
            sorted(log.sessions), broker_view(log, input.pack), strict=True
        ):
            text = self._session(input, index, session, client, retries, models)
            # Later sessions are not rendered: the task is already failed.
            if isinstance(text, RenderingFailure):
                return RenderFailed(
                    retries=tuple(retries), models=tuple(sorted(models))
                )
            sessions.append(text)

        return Rendered(
            sessions=tuple(sessions),
            retries=tuple(retries),
            models=tuple(sorted(models)),
        )

    def _session(
        self,
        input: RenderInput,
        index: int,
        session: SessionView,
        client: LlmClient,
        retries: list[Retry],
        models: set[str],
    ) -> str | RenderingFailure:
        """The session's text, rendered again on a failure up to the cap."""

        rendered = self._render(input, index, session, client, retries, models)
        for _ in range(self._settings.session_rerenders):
            # A failure is a string too, so it is the type tested.
            if not isinstance(rendered, RenderingFailure):
                return rendered
            failure = rendered

            rerendered: list[Retry] = []
            rendered = self._render(
                input, index, session, client, rerendered, models
            )
            # The re-render's record precedes the re-render's own records,
            # and it succeeds when the render it asks for does.
            succeeded = not isinstance(rendered, RenderingFailure)
            retries.append(_session_retry(failure, succeeded=succeeded))
            retries.extend(rerendered)

        return rendered

    def _render(
        self,
        input: RenderInput,
        index: int,
        session: SessionView,
        client: LlmClient,
        retries: list[Retry],
        models: set[str],
    ) -> str | RenderingFailure:
        """One render of the session from its first turn, or why it failed."""

        pack = input.pack
        personas = session_personas(pack, input.scenario_seed, index)
        plan = plan_session(session, pack, self._settings.disclosures_per_turn)

        said: list[SaidTurn] = []
        named: frozenset[str] = frozenset()
        for turn in plan:
            request = self._requests.request(
                turn,
                session=session,
                plan=plan,
                pack=pack,
                personas=personas,
                transcript=tuple(said),
            )
            accepted = self._turn(
                request, turn, session, named, pack, client, retries, models
            )
            if isinstance(accepted, RenderingFailure):
                return accepted
            named = named_after(accepted, turn, session, named)
            said.append(SaidTurn(accepted.speaker, accepted.text))

        return session_text((turn.speaker, turn.text) for turn in said)

    def _turn(
        self,
        first: LlmRequest,
        turn: PlannedTurn,
        session: SessionView,
        named: Set[str],
        pack: LoadedPack,
        client: LlmClient,
        retries: list[Retry],
        models: set[str],
    ) -> AcceptedTurn | RenderingFailure:
        """The turn's first accepted reply, or the last rejection's reason."""

        # `named` holds the handles of the entities named earlier in the
        # session.
        rejected: list[RenderingFailure] = []
        request = first
        for _ in range(1 + self._settings.turn_regenerations):
            # A client error is not the turn's failure: it raises through.
            response = client.complete(request)
            models.add(response.model)

            checked = check_turn(response.text, turn, session, named, pack)
            if not isinstance(checked, Rejection):
                retries.extend(_turn_retries(rejected, accepted=True))
                return checked
            rejected.append(checked.reason)
            request = self._requests.retry(first, response.text, checked)

        retries.extend(_turn_retries(rejected, accepted=False))

        return rejected[-1]


def _turn_retries(
    rejected: list[RenderingFailure], *, accepted: bool
) -> list[Retry]:
    """A record per rejected reply of a turn, accepted at the end or not."""

    # A retry succeeds when the attempt it asks for is accepted, so at most
    # the last one does.
    return [
        Retry(
            Stage.RENDERING,
            Level.TURN,
            reason,
            Outcome.SUCCEEDED
            if accepted and at == len(rejected) - 1
            else Outcome.FAILED,
            changes_content=False,
        )
        for at, reason in enumerate(rejected)
    ]


def _session_retry(reason: RenderingFailure, *, succeeded: bool) -> Retry:
    """The record of a session rendered again for its failed turn's reason."""

    return Retry(
        Stage.RENDERING,
        Level.SESSION,
        reason,
        Outcome.SUCCEEDED if succeeded else Outcome.FAILED,
        changes_content=False,
    )
