import re

import pytest

from mbench.core.llm_client.client import LlmClientError, LlmRequest
from mbench.rendering.broker_view import broker_view
from mbench.rendering.personas import session_personas
from mbench.rendering.planner import plan_session
from mbench.rendering.prompt import SaidTurn, TurnRequests
from mbench.rendering.renderer import Rendered, Renderer, RenderInput
from mbench.rendering.turn_loop import Broker
from mbench.startup import Benchmark
from mbench.task_builder import Task
from tests.core.llm_client.fake_client import (
    ECHO_MODEL,
    FakeClient,
    answered,
    in_order,
)
from tests.rendering.built_tasks import PLACES
from tests.rendering.scripts import passing_reply, passing_script, passing_text

LABEL = re.compile(r"\bd\d+\b")


@pytest.fixture(scope="module")
def broker(benchmark: Benchmark) -> Renderer:
    """The committed config's broker, its templates loaded once."""

    return Broker(benchmark.config.broker)


@pytest.mark.parametrize("name", PLACES)
def test_a_built_task_renders_each_session_as_its_planned_speakers_lines(
    name: str, built: dict[str, Task], benchmark: Benchmark, broker: Renderer
) -> None:
    input = _input(built[name], benchmark)
    per_turn = benchmark.config.broker.disclosures_per_turn

    with in_order(passing_script(input, per_turn)) as respond:
        rendering = broker(input, FakeClient(respond))

    assert isinstance(rendering, Rendered)
    assert rendering.retries == ()
    assert rendering.models == (ECHO_MODEL,)
    views = broker_view(input.merged_log, input.pack)
    assert len(rendering.sessions) == len(views)
    for session, text in zip(views, rendering.sessions, strict=True):
        plan = plan_session(session, input.pack, per_turn)
        lines = text.split("\n")
        for turn, line in zip(plan, lines, strict=True):
            assert line == f"{turn.speaker}: {passing_text(turn, session)}"
            assert not LABEL.search(line)


def test_each_request_shows_exactly_the_turns_accepted_before_it(
    built: dict[str, Task], benchmark: Benchmark, broker: Renderer
) -> None:
    input = _input(built["conflicting"], benchmark)
    settings = benchmark.config.broker
    requests = TurnRequests(settings)

    with in_order(
        passing_script(input, settings.disclosures_per_turn)
    ) as respond:
        fake = FakeClient(respond)
        broker(input, fake)

    expected: list[LlmRequest] = []
    for index, session in zip(
        sorted(input.merged_log.sessions),
        broker_view(input.merged_log, input.pack),
        strict=True,
    ):
        plan = plan_session(session, input.pack, settings.disclosures_per_turn)
        personas = session_personas(input.pack, input.scenario_seed, index)
        for at, turn in enumerate(plan):
            expected.append(
                requests.request(
                    turn,
                    session=session,
                    plan=plan,
                    pack=input.pack,
                    personas=personas,
                    transcript=tuple(
                        SaidTurn(said.speaker, passing_text(said, session))
                        for said in plan[:at]
                    ),
                )
            )
    assert fake.calls == expected


def test_a_client_error_reaches_the_caller_as_it_was_raised(
    built: dict[str, Task], benchmark: Benchmark, broker: Renderer
) -> None:
    input = _input(built["answerable"], benchmark)
    session = broker_view(input.merged_log, input.pack)[0]
    first, *_ = plan_session(
        session, input.pack, benchmark.config.broker.disclosures_per_turn
    )
    error = LlmClientError(503, "upstream overloaded")

    with pytest.raises(LlmClientError) as raised:
        with in_order(
            [answered(passing_reply(first, session)), error]
        ) as respond:
            broker(input, FakeClient(respond))

    assert raised.value is error


def _input(task: Task, benchmark: Benchmark) -> RenderInput:
    """What the render pass hands a renderer for the task."""

    return RenderInput(
        merged_log=task.challenge.merged_log,
        pack=benchmark.pack,
        scenario_seed=task.parameters.key.seed,
    )
