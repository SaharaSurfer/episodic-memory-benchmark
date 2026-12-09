import json
import re
from dataclasses import replace

import pytest

from mbench.core.llm_client.client import (
    LlmClientError,
    LlmRequest,
    Message,
    Role,
)
from mbench.core.regeneration_log import Level, Outcome, Retry, Stage
from mbench.rendering.broker import RenderingFailure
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
from tests.rendering.scripts import (
    passing_reply,
    passing_script,
    passing_text,
    script_with,
)

LABEL = re.compile(r"\bd\d+\b")

# The answerable task's first stating turn: the first session's second turn,
# which names its checking account for the first time.
FIRST_STATE = (0, 1)
FIRST_STATE_TEXT = "So, checking, ending 3511, active, Premier Checking, 0.36%."
FIRST_STATE_LABELS = ["d2", "d3", "d1", "d4", "d5"]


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


def test_a_turn_is_accepted_on_its_last_regeneration(
    built: dict[str, Task], benchmark: Benchmark, broker: Renderer
) -> None:
    input = _input(built["answerable"], benchmark)
    settings = benchmark.config.broker
    script = script_with(
        input,
        settings.disclosures_per_turn,
        FIRST_STATE,
        ["not a turn"] * settings.turn_regenerations,
    )

    with in_order(script) as respond:
        rendering = broker(input, FakeClient(respond))

    assert isinstance(rendering, Rendered)
    assert rendering.retries == (
        *[_turn_retry(RenderingFailure.MALFORMED_TURN, Outcome.FAILED)]
        * (settings.turn_regenerations - 1),
        _turn_retry(RenderingFailure.MALFORMED_TURN),
    )


def test_a_retry_shows_only_the_last_rejected_reply_and_why_it_failed(
    built: dict[str, Task], benchmark: Benchmark, broker: Renderer
) -> None:
    input = _input(built["answerable"], benchmark)
    foreign = json.dumps({"text": FIRST_STATE_TEXT, "cited": ["d99"]})
    unsaid = json.dumps(
        {"text": FIRST_STATE_TEXT, "cited": FIRST_STATE_LABELS[:-1]}
    )
    script = script_with(
        input,
        benchmark.config.broker.disclosures_per_turn,
        FIRST_STATE,
        [foreign, unsaid],
    )

    with in_order(script) as respond:
        fake = FakeClient(respond)
        rendering = broker(input, fake)

    # The session's first turn, then the stating turn's three attempts.
    _, first, second, third, *_ = fake.calls
    assert second == replace(
        first,
        messages=(
            *first.messages,
            Message(Role.ASSISTANT, foreign),
            Message(
                Role.USER,
                "Your previous attempt was rejected: it cited d99, which are"
                " not facts of this conversation. Write the turn again,"
                " following every rule.",
            ),
        ),
    )
    assert third == replace(
        first,
        messages=(
            *first.messages,
            Message(Role.ASSISTANT, unsaid),
            Message(
                Role.USER,
                "Your previous attempt was rejected: it did not state d5,"
                " which this turn must state. Write the turn again, following"
                " every rule.",
            ),
        ),
    )
    # A retry succeeds when the attempt after it is accepted.
    assert rendering.retries == (
        _turn_retry(RenderingFailure.FOREIGN_CITATION, Outcome.FAILED),
        _turn_retry(RenderingFailure.DISCLOSURE_UNSAID),
    )


@pytest.mark.parametrize(
    ("at", "reply", "reason", "why"),
    [
        pytest.param(
            FIRST_STATE,
            "Sure, here is the turn.",
            RenderingFailure.MALFORMED_TURN,
            "the reply was not the JSON object asked for.",
            id="not-json",
        ),
        pytest.param(
            (0, 0),
            json.dumps({"text": "customer: Hi", "cited": []}),
            RenderingFailure.MALFORMED_TURN,
            "the reply was not the JSON object asked for.",
            id="speaker-prefix",
        ),
        pytest.param(
            (0, 0),
            json.dumps({"text": "a\nb", "cited": []}),
            RenderingFailure.MALFORMED_TURN,
            "the reply was not the JSON object asked for.",
            id="two-lines",
        ),
        pytest.param(
            (0, 0),
            json.dumps({"text": ":", "cited": []}),
            RenderingFailure.MALFORMED_TURN,
            "the reply was not the JSON object asked for.",
            id="no-letter",
        ),
        pytest.param(
            (0, 0),
            json.dumps({"text": "Hello.", "cited": [], "tone": "warm"}),
            RenderingFailure.MALFORMED_TURN,
            "the reply was not the JSON object asked for.",
            id="third-field",
        ),
        pytest.param(
            FIRST_STATE,
            json.dumps({"text": FIRST_STATE_TEXT, "cited": ["d98", "d99"]}),
            RenderingFailure.FOREIGN_CITATION,
            "it cited d98, d99, which are not facts of this conversation.",
            id="foreign",
        ),
        pytest.param(
            FIRST_STATE,
            json.dumps(
                {"text": FIRST_STATE_TEXT, "cited": [*FIRST_STATE_LABELS, "d6"]}
            ),
            RenderingFailure.DISCLOSURE_OFF_TURN,
            "it cited d6, which belong to another turn: state and cite only"
            " the facts listed for this turn.",
            id="state-citing-a-later-label",
        ),
        pytest.param(
            # The second session's first raise, about its d6.
            (1, 3),
            json.dumps({"text": "And what is it on?", "cited": ["d6"]}),
            RenderingFailure.DISCLOSURE_OFF_TURN,
            "it cited d6, which belong to another turn: state and cite only"
            " the facts listed for this turn.",
            id="raise-citing-its-topic",
        ),
        pytest.param(
            # The first session's fee, of an account already named.
            (0, 3),
            json.dumps({"text": "So, $5.", "cited": ["d6"]}),
            RenderingFailure.VALUE_NOT_VERBATIM,
            'the turn does not contain "$5.00" exactly as given.',
            id="value",
        ),
        pytest.param(
            FIRST_STATE,
            json.dumps(
                {
                    "text": "So, checking, ending 3151, active, Premier"
                    " Checking, 0.63%.",
                    "cited": FIRST_STATE_LABELS,
                }
            ),
            RenderingFailure.VALUE_NOT_VERBATIM,
            'the turn does not contain "ending 3511", "0.36%" exactly as'
            " given.",
            id="anchor-at-first-naming",
        ),
        pytest.param(
            # The first session's link to the checking account ending 3511.
            (0, 11),
            json.dumps({"text": "So, checking.", "cited": ["d18"]}),
            RenderingFailure.VALUE_NOT_VERBATIM,
            'the turn does not contain "ending 3511" exactly as given.',
            id="link-target",
        ),
        pytest.param(
            FIRST_STATE,
            json.dumps(
                {"text": FIRST_STATE_TEXT, "cited": FIRST_STATE_LABELS[1:]}
            ),
            RenderingFailure.DISCLOSURE_UNSAID,
            "it did not state d2, which this turn must state.",
            id="unsaid",
        ),
    ],
)
def test_a_rejected_reply_is_retried_with_its_reason_and_recorded(
    at: tuple[int, int],
    reply: str,
    reason: RenderingFailure,
    why: str,
    built: dict[str, Task],
    benchmark: Benchmark,
    broker: Renderer,
) -> None:
    input = _input(built["answerable"], benchmark)
    script = script_with(
        input, benchmark.config.broker.disclosures_per_turn, at, [reply]
    )

    with in_order(script) as respond:
        fake = FakeClient(respond)
        rendering = broker(input, fake)

    assert isinstance(rendering, Rendered)
    (retried,) = [call for call in fake.calls if len(call.messages) > 2]
    assert retried.messages[-2:] == (
        Message(Role.ASSISTANT, reply),
        Message(
            Role.USER,
            f"Your previous attempt was rejected: {why} Write the turn again,"
            " following every rule.",
        ),
    )
    assert rendering.retries == (_turn_retry(reason),)


def _turn_retry(
    reason: RenderingFailure, outcome: Outcome = Outcome.SUCCEEDED
) -> Retry:
    """A regenerated turn's record, which changes only wording."""

    return Retry(
        Stage.RENDERING, Level.TURN, reason, outcome, changes_content=False
    )


def _input(task: Task, benchmark: Benchmark) -> RenderInput:
    """What the render pass hands a renderer for the task."""

    return RenderInput(
        merged_log=task.challenge.merged_log,
        pack=benchmark.pack,
        scenario_seed=task.parameters.key.seed,
    )
