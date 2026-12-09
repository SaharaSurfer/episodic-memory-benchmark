from mbench.config import BrokerSettings
from mbench.core.llm_client.client import LlmClient
from mbench.rendering.broker_view import SessionView, broker_view
from mbench.rendering.checks import Rejection, check_turn, named_after
from mbench.rendering.dialogue_twin import session_text
from mbench.rendering.personas import session_personas
from mbench.rendering.planner import plan_session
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
        models: set[str] = set()
        # The view lists the sessions in index order, as the table sorts.
        for index, session in zip(
            sorted(log.sessions), broker_view(log, input.pack), strict=True
        ):
            text, served = self._session(input, index, session, client)
            sessions.append(text)
            models |= served

        return Rendered(
            sessions=tuple(sessions), retries=(), models=tuple(sorted(models))
        )

    def _session(
        self,
        input: RenderInput,
        index: int,
        session: SessionView,
        client: LlmClient,
    ) -> tuple[str, set[str]]:
        """The session's text, and the models that served its calls."""

        pack = input.pack
        personas = session_personas(pack, input.scenario_seed, index)
        plan = plan_session(session, pack, self._settings.disclosures_per_turn)

        said: list[SaidTurn] = []
        models: set[str] = set()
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
            # A client error is not the turn's failure: it raises through.
            response = client.complete(request)
            models.add(response.model)

            checked = check_turn(response.text, turn, session, named, pack)
            if isinstance(checked, Rejection):
                raise NotImplementedError(
                    f"a turn of {session.label} was rejected "
                    f"({checked.reason}), and no turn is regenerated yet"
                )
            named = named_after(checked, turn, session, named)
            said.append(SaidTurn(checked.speaker, checked.text))

        return session_text((turn.speaker, turn.text) for turn in said), models
