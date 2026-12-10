from collections.abc import Sequence, Set

from mbench.config import BrokerSettings
from mbench.core.llm_client.client import LlmClient, LlmRequest
from mbench.core.regeneration_log import Level, Outcome, Retry, Stage
from mbench.packs.spec import LoadedPack
from mbench.rendering.broker import RenderingFailure, SoftFailure
from mbench.rendering.broker_view import SessionView, broker_view
from mbench.rendering.checks import (
    AcceptedTurn,
    Rejection,
    SoftRejection,
    check_turn,
    named_after,
    soft_check,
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

        said: list[AcceptedTurn] = []
        named: frozenset[str] = frozenset()
        for turn in plan:
            request = self._requests.request(
                turn,
                session=session,
                plan=plan,
                pack=pack,
                personas=personas,
                transcript=tuple(SaidTurn(t.speaker, t.text) for t in said),
            )
            accepted = self._turn(
                request,
                turn,
                session,
                named,
                said,
                pack,
                client,
                retries,
                models,
            )
            if isinstance(accepted, RenderingFailure):
                return accepted
            named = named_after(accepted, turn, session, named)
            said.append(accepted)

        return session_text((turn.speaker, turn.text) for turn in said)

    def _turn(
        self,
        first: LlmRequest,
        turn: PlannedTurn,
        session: SessionView,
        named: Set[str],
        earlier: Sequence[AcceptedTurn],
        pack: LoadedPack,
        client: LlmClient,
        retries: list[Retry],
        models: set[str],
    ) -> AcceptedTurn | RenderingFailure:
        """The turn's first accepted reply, or its last hard failure."""

        # `named` holds the handles of the entities named earlier in the
        # session, and `earlier` the turns it has accepted.
        asked_again: list[RenderingFailure | SoftFailure] = []
        hard_failures: list[RenderingFailure] = []
        soft_left = self._settings.soft_retries
        stated = {label for prior in earlier for label in prior.cited}
        request = first
        # A soft retry spends no attempt, so only the hard failures count.
        while len(hard_failures) < 1 + self._settings.turn_regenerations:
            # A client error is not the turn's failure: it raises through.
            response = client.complete(request)
            models.add(response.model)

            checked = check_turn(
                response.text, turn, session, named, stated, pack
            )
            rejection: Rejection | SoftRejection
            if isinstance(checked, Rejection):
                rejection = checked
                hard_failures.append(checked.reason)
            else:
                # Out of soft retries, a reply that passes is taken as it
                # reads.
                soft = (
                    soft_check(checked, turn, earlier, session)
                    if soft_left
                    else None
                )
                if soft is None:
                    retries.extend(_turn_retries(asked_again, accepted=True))
                    return checked
                rejection = soft
                soft_left -= 1
            asked_again.append(rejection.reason)
            request = self._requests.retry(first, response.text, rejection)

        retries.extend(_turn_retries(asked_again, accepted=False))

        return hard_failures[-1]


def _turn_retries(
    asked_again: Sequence[RenderingFailure | SoftFailure], *, accepted: bool
) -> list[Retry]:
    """A record per reply a turn asked for again, accepted at the end or not."""

    # A retry succeeds when the attempt it asks for is accepted, so at most
    # the last one does.
    return [
        Retry(
            Stage.RENDERING,
            Level.TURN,
            reason,
            Outcome.SUCCEEDED
            if accepted and at == len(asked_again) - 1
            else Outcome.FAILED,
            changes_content=False,
        )
        for at, reason in enumerate(asked_again)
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
