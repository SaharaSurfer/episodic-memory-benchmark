import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from mbench.core.llm_client.client import (
    LlmClientError,
    LlmRequest,
    Message,
    Role,
)
from mbench.core.llm_client.recording import RecordingClient
from mbench.core.regeneration_log import Level, Outcome, Retry, Stage
from mbench.rendering.broker import RenderingFailure, SoftFailure
from mbench.rendering.broker_view import SessionView, broker_view
from mbench.rendering.personas import session_personas
from mbench.rendering.planner import PlannedTurn, plan_session
from mbench.rendering.prompt import SaidTurn, TurnRequests
from mbench.rendering.renderer import (
    Rendered,
    Renderer,
    RenderFailed,
    RenderInput,
)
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
    failed_render,
    passing_reply,
    passing_script,
    passing_text,
    reply_of,
    script_at,
    script_with,
    scripted,
)

LABEL = re.compile(r"\bd\d+\b")

# The answerable task's first stating turn: the first session's second turn,
# which names its checking account for the first time.
FIRST_STATE = (0, 1)
FIRST_STATE_TEXT = "So, checking, ending 3511, active, Premier Checking, 0.36%."
FIRST_STATE_LABELS = ["d2", "d3", "d1", "d4", "d5"]
# The first stating turn said unsure: it passes the checks, not the soft ones.
HEDGED_TEXT = (
    "I think it's checking, ending 3511, active, Premier Checking, 0.36%."
)
HEDGED = json.dumps({"text": HEDGED_TEXT, "cited": FIRST_STATE_LABELS})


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
        for at, (turn, line) in enumerate(zip(plan, lines, strict=True)):
            assert line == f"{turn.speaker}: {passing_text(turn, session, at)}"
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
                        SaidTurn(
                            said.speaker, passing_text(said, session, said_at)
                        )
                        for said_at, said in enumerate(plan[:at])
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
            [answered(passing_reply(first, session, 0)), error]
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
                {
                    "text": "So, checking, ending 3511, active since 2019,"
                    " Premier Checking, 0.36%, 3 and 6 percent.",
                    "cited": FIRST_STATE_LABELS,
                }
            ),
            RenderingFailure.VALUE_NOT_VERBATIM,
            "it has a number that is not one of the given values written"
            ' exactly as given ("2019", "3", "6"). Write each value exactly as'
            " it is given in quotes, and add no other number.",
            id="stray-numbers",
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


def test_a_speaker_may_repeat_the_numbers_it_stated_earlier(
    built: dict[str, Task], benchmark: Benchmark, broker: Renderer
) -> None:
    input = _input(built["answerable"], benchmark)
    # The first session's fee, said by the speaker of its first stating
    # turn with that turn's anchor and rate: a speaker's own values are
    # neither stray numbers nor echoes.
    text = "Its fee: $5.00, on ending 3511 at 0.36%."
    state = json.dumps({"text": text, "cited": ["d6"]})
    script = script_at(
        input, benchmark.config.broker.disclosures_per_turn, (0, 3), [state]
    )

    with in_order(script) as respond:
        rendering = broker(input, FakeClient(respond))

    assert isinstance(rendering, Rendered)
    assert rendering.retries == ()
    assert f"customer: {text}" in rendering.sessions[0]


def test_a_turn_out_of_regenerations_renders_its_session_again_from_the_start(
    built: dict[str, Task], benchmark: Benchmark, broker: Renderer
) -> None:
    input = _input(built["answerable"], benchmark)
    settings = benchmark.config.broker
    per_turn = settings.disclosures_per_turn
    foreign = json.dumps({"text": FIRST_STATE_TEXT, "cited": ["d99"]})
    bad = ["not a turn"] * settings.turn_regenerations + [foreign]
    script = [
        *failed_render(input, per_turn, FIRST_STATE, bad),
        *passing_script(input, per_turn),
    ]

    with in_order(script) as respond:
        fake = FakeClient(respond)
        rendering = broker(input, fake)

    assert isinstance(rendering, Rendered)
    # The session's record takes the reason of the turn's last reply.
    assert rendering.retries == (
        *[_turn_retry(RenderingFailure.MALFORMED_TURN, Outcome.FAILED)]
        * settings.turn_regenerations,
        _turn_retry(RenderingFailure.FOREIGN_CITATION, Outcome.FAILED),
        _session_retry(RenderingFailure.FOREIGN_CITATION),
    )
    # The re-render asks for its first two turns as the first render did:
    # same plan and personas, and nothing said before them.
    rerender = FIRST_STATE[1] + len(bad)
    assert fake.calls[rerender : rerender + 2] == fake.calls[:2]


def test_a_session_failing_past_its_rerenders_leaves_the_task_render_failed(
    built: dict[str, Task], benchmark: Benchmark, broker: Renderer
) -> None:
    input = _input(built["answerable"], benchmark)
    settings = benchmark.config.broker
    attempts = 1 + settings.turn_regenerations
    turn_failed = [_turn_retry(RenderingFailure.MALFORMED_TURN, Outcome.FAILED)]
    session_failed = [
        _session_retry(RenderingFailure.MALFORMED_TURN, Outcome.FAILED)
    ]
    script = failed_render(
        input,
        settings.disclosures_per_turn,
        FIRST_STATE,
        ["not a turn"] * attempts,
    ) * (1 + settings.session_rerenders)

    # The script is used up exactly, so no later session was asked for.
    with in_order(script) as respond:
        rendering = broker(input, FakeClient(respond))

    assert rendering == RenderFailed(
        retries=(
            *(turn_failed * attempts + session_failed)
            * settings.session_rerenders,
            *turn_failed * attempts,
        ),
        models=(ECHO_MODEL,),
    )


def test_a_rerendered_sessions_repeated_first_request_is_attempt_1(
    built: dict[str, Task],
    benchmark: Benchmark,
    broker: Renderer,
    tmp_path: Path,
) -> None:
    input = _input(built["answerable"], benchmark)
    settings = benchmark.config.broker
    per_turn = settings.disclosures_per_turn
    bad = ["not a turn"] * (1 + settings.turn_regenerations)
    script = [
        *failed_render(input, per_turn, FIRST_STATE, bad),
        *passing_script(input, per_turn),
    ]

    with in_order(script) as respond:
        recording = RecordingClient(FakeClient(respond), tmp_path)
        with recording.cassette("task") as cassette:
            broker(input, cassette)

    (path,) = tmp_path.iterdir()
    lines = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    first, repeated = lines[0], lines[FIRST_STATE[1] + len(bad)]
    assert repeated["key"] == first["key"]
    assert (first["attempt"], repeated["attempt"]) == (0, 1)


def test_with_both_caps_at_0_one_bad_reply_leaves_the_task_render_failed(
    built: dict[str, Task], benchmark: Benchmark
) -> None:
    input = _input(built["answerable"], benchmark)
    settings = replace(
        benchmark.config.broker, turn_regenerations=0, session_rerenders=0
    )

    with in_order([answered("not a turn")]) as respond:
        rendering = Broker(settings)(input, FakeClient(respond))

    assert rendering == RenderFailed(
        retries=(_turn_retry(RenderingFailure.MALFORMED_TURN, Outcome.FAILED),),
        models=(ECHO_MODEL,),
    )


@pytest.mark.parametrize(
    ("at", "reply", "reason", "why"),
    [
        pytest.param(
            FIRST_STATE,
            HEDGED,
            SoftFailure.FACT_HEDGED,
            'it sounds unsure of a fact ("I think"). Say each fact plainly,'
            " as someone who knows it for sure.",
            id="hedged",
        ),
        pytest.param(
            FIRST_STATE,
            json.dumps(
                {
                    "text": FIRST_STATE_TEXT.removesuffix(".") + "?",
                    "cited": FIRST_STATE_LABELS,
                }
            ),
            SoftFailure.FACT_ASKED,
            "it asks a question, and this turn tells. Say each fact as a"
            " plain statement, with no question in the turn.",
            id="asked",
        ),
        pytest.param(
            # The first session's fee, said by the speaker of its first
            # stating turn, opening as that turn's passing text does.
            (0, 3),
            json.dumps(
                {"text": "So b checking, it is $5.00.", "cited": ["d6"]}
            ),
            SoftFailure.OPENING_REPEATED,
            "it opens like one of your earlier turns. Your earlier openings:"
            ' "so b checking...". Open this turn in a new way.',
            id="opening",
        ),
        pytest.param(
            # The ack after the first stating turn, repeating its rate.
            (0, 2),
            json.dumps({"text": "Noted, 0.36% it is.", "cited": []}),
            SoftFailure.VALUE_ECHOED,
            'it repeats "0.36%", which an earlier turn already said. Say only'
            " what this turn is for: don't repeat a value already given.",
            id="echoed",
        ),
    ],
)
def test_a_reply_reading_badly_is_retried_with_its_soft_reason_and_recorded(
    at: tuple[int, int],
    reply: str,
    reason: SoftFailure,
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
    assert rendering.retries == (_soft_retry(reason),)


def test_a_turn_out_of_soft_retries_is_accepted_as_it_reads(
    built: dict[str, Task], benchmark: Benchmark
) -> None:
    input = _input(built["answerable"], benchmark)
    settings = replace(benchmark.config.broker, soft_retries=2)
    script = script_at(
        input, settings.disclosures_per_turn, FIRST_STATE, [HEDGED] * 3
    )

    with in_order(script) as respond:
        rendering = Broker(settings)(input, FakeClient(respond))

    assert isinstance(rendering, Rendered)
    assert rendering.retries == (
        _soft_retry(SoftFailure.FACT_HEDGED, Outcome.FAILED),
        _soft_retry(SoftFailure.FACT_HEDGED),
    )
    line = rendering.sessions[0].split("\n")[FIRST_STATE[1]]
    assert line.endswith(f": {HEDGED_TEXT}")


def test_soft_failures_on_every_turn_spend_no_attempt_and_fail_no_task(
    built: dict[str, Task], benchmark: Benchmark
) -> None:
    input = _input(built["answerable"], benchmark)
    # No hard attempt to spare: a soft retry that spent one would fail.
    settings = replace(
        benchmark.config.broker,
        turn_regenerations=0,
        session_rerenders=0,
        soft_retries=2,
    )
    opened: set[tuple[int, str]] = set()

    def same_opening(
        at: tuple[int, int], turn: PlannedTurn, session: SessionView
    ) -> list[str]:
        """Every turn opening alike: each speaker's later turns repeat it."""

        text = f"Same as ever, {passing_text(turn, session, at[1])}"
        speaker = (at[0], turn.speaker)
        first = speaker not in opened
        opened.add(speaker)

        return [reply_of(turn, text)] * (1 if first else 3)

    script = scripted(input, settings.disclosures_per_turn, same_opening)

    with in_order(script) as respond:
        rendering = Broker(settings)(input, FakeClient(respond))

    assert isinstance(rendering, Rendered)
    # Two records for each of the 154 turns after its speaker's first in a
    # session.
    assert (
        rendering.retries
        == (
            _soft_retry(SoftFailure.OPENING_REPEATED, Outcome.FAILED),
            _soft_retry(SoftFailure.OPENING_REPEATED),
        )
        * 154
    )


def test_a_hard_failure_after_a_soft_retry_spends_an_attempt(
    built: dict[str, Task], benchmark: Benchmark
) -> None:
    input = _input(built["answerable"], benchmark)
    settings = replace(
        benchmark.config.broker,
        turn_regenerations=0,
        session_rerenders=0,
        soft_retries=2,
    )
    script = failed_render(
        input, settings.disclosures_per_turn, FIRST_STATE, [HEDGED, "not a"]
    )

    with in_order(script) as respond:
        rendering = Broker(settings)(input, FakeClient(respond))

    assert rendering == RenderFailed(
        retries=(
            _soft_retry(SoftFailure.FACT_HEDGED, Outcome.FAILED),
            _turn_retry(RenderingFailure.MALFORMED_TURN, Outcome.FAILED),
        ),
        models=(ECHO_MODEL,),
    )


def test_with_soft_retries_at_0_a_reply_reading_badly_is_accepted(
    built: dict[str, Task], benchmark: Benchmark
) -> None:
    input = _input(built["answerable"], benchmark)
    settings = replace(benchmark.config.broker, soft_retries=0)
    script = script_at(
        input, settings.disclosures_per_turn, FIRST_STATE, [HEDGED]
    )

    with in_order(script) as respond:
        rendering = Broker(settings)(input, FakeClient(respond))

    assert isinstance(rendering, Rendered)
    assert rendering.retries == ()
    line = rendering.sessions[0].split("\n")[FIRST_STATE[1]]
    assert line.endswith(f": {HEDGED_TEXT}")


def _soft_retry(
    reason: SoftFailure, outcome: Outcome = Outcome.SUCCEEDED
) -> Retry:
    """A turn asked for again for how it reads, which changes only wording."""

    return Retry(
        Stage.RENDERING, Level.TURN, reason, outcome, changes_content=False
    )


def _session_retry(
    reason: RenderingFailure, outcome: Outcome = Outcome.SUCCEEDED
) -> Retry:
    """A re-rendered session's record, which changes only wording."""

    return Retry(
        Stage.RENDERING, Level.SESSION, reason, outcome, changes_content=False
    )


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
