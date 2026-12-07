from dataclasses import dataclass

from mbench.config import BrokerSettings
from mbench.core.llm_client.client import LlmClient, LlmRequest, Message, Role
from mbench.core.regeneration_log import Level, Outcome, Retry, Stage
from mbench.rendering.broker import RenderingFailure
from mbench.rendering.renderer import Rendered, RenderFailed, RenderInput

# The retry the retrying stub returns: its first session's turn said again.
TURN_RETRY = Retry(
    Stage.RENDERING,
    Level.TURN,
    RenderingFailure.MALFORMED_TURN,
    Outcome.SUCCEEDED,
    changes_content=False,
)

# The retry the failing stub returns: a session re-rendered to no avail.
SESSION_RETRY = Retry(
    Stage.RENDERING,
    Level.SESSION,
    RenderingFailure.VALUE_NOT_VERBATIM,
    Outcome.FAILED,
    changes_content=False,
)


def stub_request(
    broker: BrokerSettings, scenario_seed: int, index: int
) -> LlmRequest:
    """The one request the stub sends for a session of a task's backbone."""

    return LlmRequest(
        model=broker.model,
        provider=broker.provider,
        messages=(
            Message(Role.USER, f"backbone {scenario_seed} session {index}"),
        ),
        sampling=broker.sampling,
        response_schema=None,
    )


@dataclass(frozen=True)
class StubRenderer:
    """A renderer sending one request per session, its texts the sessions."""

    broker: BrokerSettings

    def __call__(self, input: RenderInput, client: LlmClient) -> Rendered:
        """Each session's text and the models that served them."""

        responses = [
            client.complete(
                stub_request(self.broker, input.scenario_seed, index)
            )
            for index in sorted(input.merged_log.sessions)
        ]

        return Rendered(
            sessions=tuple(response.text for response in responses),
            retries=(),
            models=tuple(sorted({response.model for response in responses})),
        )


@dataclass(frozen=True)
class RetryingStubRenderer:
    """The stub, sending its first session's request again as a turn retry."""

    broker: BrokerSettings

    def __call__(self, input: RenderInput, client: LlmClient) -> Rendered:
        """The stub's rendering, its first session the repeat's text."""

        rendered = StubRenderer(self.broker)(input, client)
        first = min(input.merged_log.sessions)
        again = client.complete(
            stub_request(self.broker, input.scenario_seed, first)
        )

        return Rendered(
            sessions=(again.text, *rendered.sessions[1:]),
            retries=(TURN_RETRY,),
            models=tuple(sorted({*rendered.models, again.model})),
        )


@dataclass(frozen=True)
class FailingStubRenderer:
    """The stub, giving up on the tasks of chosen seeds after a retry."""

    broker: BrokerSettings
    failing_seeds: frozenset[int]

    def __call__(
        self, input: RenderInput, client: LlmClient
    ) -> Rendered | RenderFailed:
        """The stub's rendering, or a failure after its session retry."""

        rendered = StubRenderer(self.broker)(input, client)
        if input.scenario_seed not in self.failing_seeds:
            return rendered

        return RenderFailed(retries=(SESSION_RETRY,), models=rendered.models)
