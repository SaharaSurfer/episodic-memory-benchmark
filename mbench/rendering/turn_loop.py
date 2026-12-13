from collections.abc import Mapping
from functools import partial

from mbench.config import BrokerSettings
from mbench.core.llm_client.client import LlmClient, LlmRequest, LlmResponse
from mbench.core.regeneration_log import Retry
from mbench.packs.spec import LoadedPack, Persona
from mbench.rendering.broker import RenderingFailure
from mbench.rendering.checks import Rejection, check_turn, soft_check
from mbench.rendering.dialogue_twin import session_text
from mbench.rendering.ladder import (
    Climbed,
    Passed,
    Previous,
    Rejected,
    Verdict,
    climb_turn,
    rerender_session,
)
from mbench.rendering.personas import session_personas
from mbench.rendering.planner import Plan, PlannedTurn, planned_sessions
from mbench.rendering.prompt import TurnRequests
from mbench.rendering.renderer import (
    Rendered,
    RenderFailed,
    Rendering,
    RenderInput,
)
from mbench.rendering.session_so_far import AcceptedTurn, SessionSoFar


class Broker:
    """The renderer: each session planned, then said one turn per call."""

    def __init__(self, settings: BrokerSettings) -> None:
        """Bind the model, provider, sampling and counts, and load the texts."""

        self._settings = settings
        self._requests = TurnRequests(settings)

    def __call__(self, input: RenderInput, client: LlmClient) -> Rendering:
        """The task's sessions in order, or its failure at the first to fail."""

        noted = _ModelsNoted(client)
        sessions: list[str] = []
        retries: tuple[Retry, ...] = ()
        for index, plan in planned_sessions(
            input, self._settings.disclosures_per_turn
        ):
            personas = session_personas(input.pack, input.scenario_seed, index)
            climbed = rerender_session(
                partial(self._render, plan, personas, input.pack, noted),
                rerenders=self._settings.session_rerenders,
            )
            retries += climbed.retries
            # Later sessions are not rendered: the task is already failed.
            # A failure is a string too, so it is the type tested.
            if isinstance(climbed.result, RenderingFailure):
                return RenderFailed(retries=retries, models=noted.served)
            sessions.append(climbed.result)

        return Rendered(
            sessions=tuple(sessions), retries=retries, models=noted.served
        )

    def _render(
        self,
        plan: Plan,
        personas: Mapping[str, Persona],
        pack: LoadedPack,
        client: LlmClient,
    ) -> Climbed[str | RenderingFailure]:
        """One render of the session from its first turn, or why it failed."""

        so_far = SessionSoFar()
        retries: tuple[Retry, ...] = ()
        for turn in plan.turns:
            first = self._requests.request(
                turn, plan=plan, pack=pack, personas=personas, so_far=so_far
            )
            climbed = self._turn(first, turn, plan, so_far, pack, client)
            retries += climbed.retries
            if isinstance(climbed.result, RenderingFailure):
                return Climbed(climbed.result, retries)
            so_far = so_far.accept(climbed.result, turn)

        return Climbed(session_text(so_far.transcript), retries)

    def _turn(
        self,
        first: LlmRequest,
        turn: PlannedTurn,
        plan: Plan,
        so_far: SessionSoFar,
        pack: LoadedPack,
        client: LlmClient,
    ) -> Climbed[AcceptedTurn | RenderingFailure]:
        """The turn climbed: its request, the checks, its retry request."""

        def attempt(previous: Previous | None) -> Verdict:
            """The checks' verdict on a reply to the request or its retry."""

            request = (
                first
                if previous is None
                else self._requests.retry(first, *previous)
            )
            # A client error is not the turn's failure: it raises through.
            text = client.complete(request).text

            checked = check_turn(text, turn, plan, so_far, pack)
            if isinstance(checked, Rejection):
                return Rejected(text, checked)
            return Passed(
                checked, soft_check(checked, turn, so_far, plan), text
            )

        return climb_turn(
            attempt,
            regenerations=self._settings.turn_regenerations,
            soft_retries=self._settings.soft_retries,
        )


class _ModelsNoted:
    """A client noting the model that served each of its responses."""

    def __init__(self, client: LlmClient) -> None:
        """Answer through the client, no model noted yet."""

        self._client = client
        self._served: set[str] = set()

    def complete(self, request: LlmRequest) -> LlmResponse:
        """The client's response, its model noted."""

        response = self._client.complete(request)
        self._served.add(response.model)

        return response

    @property
    def served(self) -> tuple[str, ...]:
        """The distinct models that served the calls so far, sorted."""

        return tuple(sorted(self._served))
