from dataclasses import dataclass

from mbench.config import BrokerSettings
from mbench.core.llm_client.client import LlmClient, LlmRequest, Message, Role
from mbench.rendering.renderer import Rendered, RenderInput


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
