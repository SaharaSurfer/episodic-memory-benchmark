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
from mbench.rendering.renderer import Rendered, Rendering, RenderInput


class Broker:
    """The renderer: each session planned, then said one turn per call."""

    def __init__(self, settings: BrokerSettings) -> None:
        """Bind the model, provider, sampling and counts, and load the texts."""

        self._settings = settings
        self._requests = TurnRequests(settings)

    def __call__(self, input: RenderInput, client: LlmClient) -> Rendering:
        """The task's sessions in order, and the models that served them."""

        log = input.merged_log
        sessions: list[str] = []
        retries: list[Retry] = []
        models: set[str] = set()
        # The view lists the sessions in index order, as the table sorts.
        for index, session in zip(
            sorted(log.sessions), broker_view(log, input.pack), strict=True
        ):
            text = self._session(input, index, session, client, retries, models)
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
    ) -> str:
        """The session's text, its retries and served models kept as made."""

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
    ) -> AcceptedTurn:
        """The turn's first accepted reply, each rejected one retried."""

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
                retries.extend(_turn_retries(rejected))
                return checked
            rejected.append(checked.reason)
            request = self._requests.retry(first, response.text, checked)

        raise NotImplementedError(
            f"a turn of {session.label} ran out of regenerations "
            f"({rejected[-1]}), and no session is re-rendered yet"
        )


def _turn_retries(rejected: list[RenderingFailure]) -> list[Retry]:
    """A record per rejected reply of a turn that was then accepted."""

    # A retry succeeds when the attempt it asks for is accepted, so only the
    # last one does.
    return [
        Retry(
            Stage.RENDERING,
            Level.TURN,
            reason,
            Outcome.SUCCEEDED if at == len(rejected) - 1 else Outcome.FAILED,
            changes_content=False,
        )
        for at, reason in enumerate(rejected)
    ]
