import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from mbench.config import Cell
from mbench.core.llm_client.batch_transport import BatchStatus, BilledCost
from mbench.core.llm_client.client import (
    LlmRequest,
    LlmResponse,
    Message,
    Role,
    Usage,
)
from mbench.core.llm_client.recording import RecordingClient
from mbench.evaluation.conditions import Condition
from mbench.evaluation.cost_report import (
    Basis,
    BilledBatches,
    Calls,
    CostReport,
    LevelCost,
    NoCassette,
    ProjectedCost,
    RenderCost,
    cost_report,
    cost_text,
    projection,
    projection_text,
    render_usages,
)
from mbench.evaluation.evaluation_config import (
    CallPath,
    EvaluationConfig,
    StoppingRule,
    SubjectSettings,
)
from mbench.evaluation.pooled_runs import (
    BatchRun,
    PooledAnswer,
    PooledBatch,
    PooledRuns,
    RenderedTask,
    read_runs,
)
from mbench.evaluation.run_directory import (
    AnswerRecord,
    EndedBatch,
    write_run_file,
)
from mbench.evaluation.scoring import AnswerClass, Score
from mbench.evaluation.units import Unit, custom_id
from mbench.render_pass import cassette_label
from mbench.task import BatchParameters, TaskPlace
from tests.batches import SIMPLEST, metadata_batch
from tests.core.llm_client.fake_client import FakeClient, in_order

# Cells of their own levels: a report reads only metadata, so nothing is
# built and no grid need hold them, and the tests' level never moves them.
AT_8 = Cell(8, SIMPLEST.spec)
AT_20 = Cell(20, SIMPLEST.spec)
BATCH = BatchParameters(7, (AT_8, AT_20), 2)


def _subject(
    name: str,
    input_price: float,
    output_price: float,
    path: CallPath = CallPath.SYNC,
) -> SubjectSettings:
    """A Subject of that name, prices and path, on a model of the same name."""

    return SubjectSettings(
        name=name,
        model=f"maker/{name}",
        provider="maker",
        card={},
        sampling={},
        path=path,
        request_bytes=400_000,
        input_price=input_price,
        output_price=output_price,
    )


CONFIG = EvaluationConfig(
    subjects=(
        _subject("cheap", 1, 4),
        _subject("dear", 0.5, 40),
        _subject("bulk", 0.5, 40, CallPath.BATCH),
    ),
    stopping_rule=StoppingRule(
        big="dear",
        small=("cheap",),
        floor=0.1,
        ceiling=0.9,
        alpha=0.05,
        gap=10,
    ),
)


# The batch and run the pooled runs are of; a report reads no directory.
BATCH_DIR = Path("/batches/batch")
RUN = Path("/runs/run")
# Every task of the batch, rendered.
RENDERED = tuple(
    RenderedTask(BATCH_DIR, place, task) for place, task in BATCH.tasks()
)


def _read(
    answered: Mapping[tuple[Cell, int, str], Sequence[Usage]],
) -> PooledRuns:
    """The batch and its run read: each unit's usages in condition order."""

    answers = tuple(
        PooledAnswer(
            0,
            TaskPlace(cell, index),
            subject,
            AnswerRecord(
                condition=condition,
                response=LlmResponse(
                    text="{}",
                    model=f"maker/{subject}",
                    provider="maker",
                    usage=usage,
                ),
                constrained=True,
                score=Score(AnswerClass.OTHER),
            ),
        )
        for (cell, index, subject), usages in answered.items()
        for condition, usage in zip(Condition, usages, strict=True)
    )

    # The cost report reads no unit owed.
    return PooledRuns(
        pairs=(BatchRun(BATCH_DIR, RUN),),
        answers=answers,
        blocked=(),
        left_out=(),
        rendered=RENDERED,
        not_answered=(),
        units=len(answered),
        levels=(8, 20),
    )


def _usages(
    costs: Mapping[TaskPlace, Sequence[float | None]],
) -> dict[RenderedTask, tuple[Usage, ...] | None]:
    """Each rendered task's render calls, a call per cost; else no cassette."""

    given = {
        place: tuple(Usage(100, 20, cost=cost) for cost in task_costs)
        for place, task_costs in costs.items()
    }

    return {task: given.get(task.place) for task in RENDERED}


def _report(
    answered: Mapping[tuple[Cell, int, str], Sequence[Usage]],
    costs: Mapping[TaskPlace, Sequence[float | None]] | None = None,
    ended: Sequence[PooledBatch] = (),
) -> CostReport:
    """The cost report of the answers, the render calls' costs and batches."""

    return cost_report(
        CONFIG, _read(answered), _usages(costs or {}), tuple(ended)
    )


def _same(usage: Usage) -> tuple[Usage, ...]:
    """The usage under every condition."""

    return (usage,) * len(Condition)


TURN = LlmRequest(
    model="maker/renderer",
    provider="maker",
    messages=(Message(Role.USER, "Next turn."),),
    sampling={},
    response_schema=None,
)


def _rendered(
    store: Path, costs: Mapping[TaskPlace, Sequence[float | None]]
) -> Path:
    """A store holding each task's render cassette: a call per cost given."""

    parameters = dict(BATCH.tasks())
    for place, task_costs in costs.items():
        script = [
            LlmResponse(
                text="A turn.",
                model="maker/renderer",
                provider="maker",
                usage=Usage(100, 20, cost=cost),
            )
            for cost in task_costs
        ]
        label = cassette_label(parameters[place])
        with (
            in_order(script) as respond,
            RecordingClient(FakeClient(respond), store).cassette(
                label
            ) as client,
        ):
            for _ in task_costs:
                client.complete(TURN)

    return store


NO_ANSWERS = LevelCost(
    tasks=0,
    input_tokens=None,
    output_tokens=None,
    reasoning_tokens=None,
    reasoning_reported=0,
    context_tokens=None,
    dollars=None,
)


def test_each_level_has_the_means_over_its_tasks() -> None:
    answered = {
        (AT_8, 0, "cheap"): _same(
            Usage(100, 10, cost=0.001, reasoning_tokens=4)
        ),
        (AT_8, 1, "cheap"): _same(Usage(201, 30, cost=0.003)),
        (AT_20, 0, "cheap"): _same(
            Usage(900, 50, cost=0.02, reasoning_tokens=9)
        ),
    }

    costs = _report(answered).costs

    # Reasoning tokens are a mean over the answers that report them, as an
    # unknown count is no zero.
    assert costs["cheap"][Condition.GRAPH_FULL] == {
        8: LevelCost(
            tasks=2,
            input_tokens=Fraction(301, 2),
            output_tokens=Fraction(20),
            reasoning_tokens=Fraction(4),
            reasoning_reported=1,
            context_tokens=Fraction(0),
            dollars=Fraction(2, 1000),
        ),
        20: LevelCost(
            tasks=1,
            input_tokens=Fraction(900),
            output_tokens=Fraction(50),
            reasoning_tokens=Fraction(9),
            reasoning_reported=1,
            context_tokens=Fraction(0),
            dollars=Fraction(2, 100),
        ),
    }
    assert costs["dear"][Condition.GRAPH_FULL] == {
        8: NO_ANSWERS,
        20: NO_ANSWERS,
    }


def test_context_tokens_are_the_input_beyond_closed_books_on_the_task() -> None:
    answered = {
        (AT_8, 0, "cheap"): tuple(
            Usage(input_tokens, 5, cost=0.0)
            for input_tokens in (100, 300, 500, 1100, 2100)
        ),
        (AT_8, 1, "cheap"): tuple(
            Usage(input_tokens, 5, cost=0.0)
            for input_tokens in (140, 320, 560, 1240, 2141)
        ),
    }

    costs = _report(answered).costs

    assert {
        condition.value: by_level[8].context_tokens
        for condition, by_level in costs["cheap"].items()
    } == {
        "closed_book": Fraction(0),
        "graph_oracle": Fraction(190),
        "dialogue_oracle": Fraction(410),
        "graph_full": Fraction(1050),
        "dialogue_full": Fraction(4001, 2),
    }


def test_a_call_reporting_no_cost_is_priced_from_the_config_and_counted() -> (
    None
):
    unpriced = Usage(1000, 500, cost=None, reasoning_tokens=200)
    answered = {
        (AT_8, 0, "cheap"): _same(Usage(1000, 500, cost=0.25)),
        (AT_8, 0, "dear"): (
            unpriced,
            *_same(Usage(1000, 500, cost=0.25))[1:4],
            unpriced,
        ),
        (AT_8, 0, "bulk"): (
            unpriced,
            *_same(Usage(1000, 500, cost=0.25))[1:],
        ),
    }

    report = _report(answered)

    # 1,000 tokens in at $0.50 and 500 out at $40 a million; the reasoning
    # tokens are among those out, so they add nothing.
    dear = report.costs["dear"]
    assert dear[Condition.CLOSED_BOOK][8].dollars == Fraction(205, 10_000)
    assert dear[Condition.GRAPH_ORACLE][8].dollars == Fraction(1, 4)
    assert dear[Condition.DIALOGUE_FULL][8].dollars == Fraction(205, 10_000)
    # The config's prices are sync prices, and the batch path pays half.
    bulk = report.costs["bulk"]
    assert bulk[Condition.CLOSED_BOOK][8].dollars == Fraction(205, 20_000)
    assert bulk[Condition.GRAPH_ORACLE][8].dollars == Fraction(1, 4)
    assert report.calls == {
        "cheap": Calls(calls=5, priced=0, no_usage=0),
        "dear": Calls(calls=5, priced=2, no_usage=0),
        "bulk": Calls(calls=5, priced=1, no_usage=0),
    }


def test_a_call_reporting_no_usage_is_left_out_of_the_means_and_counted() -> (
    None
):
    # A response without usage is read back as nothing used and no cost.
    nothing = Usage(0, 0, cost=None)
    answered = {
        (AT_8, 0, "cheap"): (
            nothing,
            *_same(Usage(1000, 10, cost=0.5))[1:],
        ),
        (AT_8, 1, "cheap"): (
            Usage(100, 10, cost=0.25),
            *_same(Usage(400, 10, cost=0.75))[1:],
        ),
    }

    report = _report(answered)

    # Task 0's closed book is unknown, so its context is too.
    cheap = report.costs["cheap"]
    assert cheap[Condition.CLOSED_BOOK][8] == LevelCost(
        tasks=1,
        input_tokens=Fraction(100),
        output_tokens=Fraction(10),
        reasoning_tokens=None,
        reasoning_reported=0,
        context_tokens=Fraction(0),
        dollars=Fraction(1, 4),
    )
    assert cheap[Condition.GRAPH_FULL][8] == LevelCost(
        tasks=2,
        input_tokens=Fraction(700),
        output_tokens=Fraction(10),
        reasoning_tokens=None,
        reasoning_reported=0,
        context_tokens=Fraction(300),
        dollars=Fraction(5, 8),
    )
    assert report.calls["cheap"] == Calls(calls=10, priced=0, no_usage=1)


def test_the_text_says_how_many_tasks_reasoning_is_over_if_some_lack_it() -> (
    None
):
    answered = {
        (AT_8, 0, "cheap"): _same(
            Usage(100, 10, cost=0.001, reasoning_tokens=4)
        ),
        (AT_8, 1, "cheap"): _same(Usage(200, 30, cost=0.003)),
        (AT_20, 0, "cheap"): _same(
            Usage(900, 50, cost=0.02, reasoning_tokens=9)
        ),
    }

    text = cost_text(_report(answered))

    lines = text.splitlines()
    assert [
        line for line in lines if line.startswith("cheap    graph_full")
    ] == [
        "cheap    graph_full                  8      2  150.0    20.0"
        "  4.0 (1/2)      0.0  0.002000",
        "cheap    graph_full                 20      1  900.0    50.0"
        "        9.0      0.0  0.020000",
    ]


def test_the_render_cost_per_session_is_the_summed_cost_over_the_sessions() -> (
    None
):
    costs = {
        TaskPlace(AT_8, 0): (0.01, 0.03),
        TaskPlace(AT_8, 1): (0.02, None),
        TaskPlace(AT_20, 0): (0.1, 0.06),
        TaskPlace(AT_20, 1): (0.04,),
    }

    report = _report({}, costs)

    # A call reporting no cost adds no dollars: no config prices the
    # renderer.
    assert report.render == {
        8: RenderCost(
            tasks=2, sessions=16, calls=4, no_cost=1, dollars=Fraction(6, 100)
        ),
        20: RenderCost(
            tasks=2, sessions=40, calls=3, no_cost=0, dollars=Fraction(2, 10)
        ),
    }
    assert report.render_total == RenderCost(
        tasks=4, sessions=56, calls=7, no_cost=1, dollars=Fraction(26, 100)
    )
    assert report.render_total.per_session == Fraction(26, 5600)
    assert report.no_cassette == ()


def _empty_run(path: Path) -> Path:
    """A run of the batch holding no answer."""

    write_run_file(path, BATCH)

    return path


def _by_place(
    usages: Mapping[RenderedTask, tuple[Usage, ...] | None],
) -> list[tuple[TaskPlace, tuple[Usage, ...] | None]]:
    """The render usages by the place of each task, in their order."""

    return [(task.place, task_usages) for task, task_usages in usages.items()]


def test_a_task_not_yet_rendered_is_looked_for_in_no_cassette(
    tmp_path: Path,
) -> None:
    batch = metadata_batch(
        tmp_path / "batch", BATCH, unrendered=[TaskPlace(AT_8, 1)]
    )
    store = _rendered(
        tmp_path / "store",
        {
            TaskPlace(AT_8, 0): (0.01,),
            TaskPlace(AT_20, 0): (0.5,),
            TaskPlace(AT_20, 1): (0.5,),
        },
    )
    read = read_runs(CONFIG, [BatchRun(batch, _empty_run(tmp_path / "run"))])

    usages = render_usages(store, read.rendered)

    assert _by_place(usages) == [
        (TaskPlace(AT_8, 0), (Usage(100, 20, cost=0.01),)),
        (TaskPlace(AT_20, 0), (Usage(100, 20, cost=0.5),)),
        (TaskPlace(AT_20, 1), (Usage(100, 20, cost=0.5),)),
    ]


def test_a_task_with_no_render_cassette_maps_to_none(tmp_path: Path) -> None:
    batch = metadata_batch(
        tmp_path / "batch", BATCH, render_failed=[TaskPlace(AT_20, 0)]
    )
    store = _rendered(
        tmp_path / "store",
        {TaskPlace(AT_8, 0): (0.01,), TaskPlace(AT_20, 0): (0.5,)},
    )
    read = read_runs(CONFIG, [BatchRun(batch, _empty_run(tmp_path / "run"))])

    usages = render_usages(store, read.rendered)

    # A render-failed task is no rendered task, so its cassette is not
    # looked for.
    assert _by_place(usages) == [
        (TaskPlace(AT_8, 0), (Usage(100, 20, cost=0.01),)),
        (TaskPlace(AT_8, 1), None),
        (TaskPlace(AT_20, 1), None),
    ]


def test_a_batch_given_with_two_runs_has_its_tasks_once(tmp_path: Path) -> None:
    batch = metadata_batch(tmp_path / "batch", BATCH)
    store = _rendered(tmp_path / "store", {TaskPlace(AT_8, 0): (0.01,)})
    first, second = (
        _empty_run(tmp_path / "first"),
        _empty_run(tmp_path / "second"),
    )
    read = read_runs(CONFIG, [BatchRun(batch, first), BatchRun(batch, second)])

    usages = render_usages(store, read.rendered)

    # Its two runs answer the same tasks, rendered once on one cassette each.
    assert _by_place(usages) == [
        (TaskPlace(AT_8, 0), (Usage(100, 20, cost=0.01),)),
        (TaskPlace(AT_8, 1), None),
        (TaskPlace(AT_20, 0), None),
        (TaskPlace(AT_20, 1), None),
    ]


def test_a_task_with_no_render_cassette_is_named_and_left_out() -> None:
    at_8_0, at_8_1, _, at_20_1 = RENDERED
    usages = {
        at_8_0: (Usage(100, 20, cost=0.01),),
        at_8_1: None,
        at_20_1: None,
    }

    report = cost_report(CONFIG, _read({}), usages, ())

    assert report.render_total == RenderCost(
        tasks=1, sessions=8, calls=1, no_cost=0, dollars=Fraction(1, 100)
    )
    assert report.no_cassette == (
        NoCassette(BATCH_DIR, TaskPlace(AT_8, 1)),
        NoCassette(BATCH_DIR, TaskPlace(AT_20, 1)),
    )
    lines = cost_text(report).splitlines()
    render_title = lines.index(
        "Render cost per num_sessions level, from the render cassettes of the"
        " batches' rendered tasks (1 of 3; those with none named below;"
        " a call reporting no cost adds no dollars)"
    )
    assert lines[render_title + 1 :] == [
        "num_sessions  tasks  sessions per task  calls  no cost"
        "  dollars per task  dollars per session",
        "8                 1                8.0      1        0"
        "          0.010000             0.001250",
        "20                0                  -      0        0"
        "                 -                    -",
        "all               1                8.0      1        0"
        "          0.010000             0.001250",
        "",
        "Rendered tasks with no render cassette, left out of the render cost",
        "Batch" + " " * (len(str(BATCH_DIR)) - 3) + "Task",
        f"{BATCH_DIR}  8-1-latest-0-answerable-0/1",
        f"{BATCH_DIR}  20-1-latest-0-answerable-0/1",
    ]


def test_the_projection_takes_input_as_linear_in_the_sessions() -> None:
    costs = {TaskPlace(AT_8, 0): (0.05, 0.03), TaskPlace(AT_8, 1): (None,)}
    answered = {
        (AT_8, 0, "cheap"): tuple(
            Usage(input_tokens, 10, cost=None)
            for input_tokens in (100, 260, 340, 900, 1700)
        ),
        (AT_8, 1, "cheap"): tuple(
            Usage(input_tokens, 30, cost=None)
            for input_tokens in (120, 280, 360, 920, 1720)
        ),
        (AT_20, 0, "cheap"): tuple(
            Usage(input_tokens, 50, cost=None, reasoning_tokens=9)
            for input_tokens in (110, 510, 710, 2470, 4110)
        ),
    }
    report = _report(answered, costs)

    projected = projection(CONFIG, report, [40])

    # Over all three tasks: closed book's input is 110, and the graph's full
    # context 800, 800 and 2,360 tokens over 8, 8 and 20 sessions, so 110 a
    # session. Output is 30 under every condition.
    assert projected.basis["cheap"][Condition.GRAPH_FULL] == Basis(
        tasks=3,
        closed_book_input=Fraction(110),
        context_per_session=Fraction(110),
        output_tokens=Fraction(30),
        reasoning_tokens=Fraction(9),
        price_ratio=Fraction(1),
    )
    # Priced from the config, $1 in and $4 out a million, as the calls were.
    assert projected.per_task["cheap"] == {
        Condition.CLOSED_BOOK: {
            40: ProjectedCost(Fraction(110), Fraction(230, 10**6))
        },
        Condition.GRAPH_ORACLE: {
            40: ProjectedCost(Fraction(910), Fraction(1030, 10**6))
        },
        Condition.DIALOGUE_ORACLE: {
            40: ProjectedCost(Fraction(1310), Fraction(1430, 10**6))
        },
        Condition.GRAPH_FULL: {
            40: ProjectedCost(Fraction(4510), Fraction(4630, 10**6))
        },
        Condition.DIALOGUE_FULL: {
            40: ProjectedCost(Fraction(8110), Fraction(8230, 10**6))
        },
    }
    # 108 tasks, each $15,550 a million over its five calls.
    assert projected.evaluation["cheap"] == {40: Fraction(16794, 10_000)}
    # A Subject that answered nothing can't be projected.
    assert projected.evaluation["dear"] == {40: None}
    # $0.08 over the 16 sessions of the two tasks rendered, a call with no
    # cost adding nothing: 40 sessions a task at $0.005, 108 tasks.
    assert projected.render == {40: Fraction(216, 10)}
    assert projected.total is None


def _linear(sessions: int, cost: bool) -> tuple[Usage, ...]:
    """A task's usages: 100 tokens in plus some a session, 20 out.

    With a cost, each reports twice what cheap's prices make of it.
    """

    return tuple(
        Usage(
            100 + per_session * sessions,
            20,
            cost=(180 + per_session * sessions) * 2 / 10**6 if cost else None,
        )
        for per_session in (0, 10, 20, 50, 100)
    )


# Three Subjects' answers, their input linear in the sessions.
LINEAR = {
    (cell, index, subject.name): _linear(
        cell.num_sessions, cost=subject.name == "cheap"
    )
    for cell, index in ((AT_8, 0), (AT_8, 1), (AT_20, 0))
    for subject in CONFIG.subjects
}


@pytest.fixture
def linear() -> CostReport:
    """A report of three Subjects whose input is linear in the sessions.

    Cheap's calls report their cost; the others' are priced from the config.
    """

    return _report(LINEAR, {TaskPlace(AT_8, 0): (0.0008,)})


def test_projecting_to_the_levels_measured_gives_their_figures_108_times(
    linear: CostReport,
) -> None:
    projected = projection(CONFIG, linear, linear.levels)

    # Each call reports twice what $1 in and $4 out a million make of it.
    per_call = {
        8: [(100, 360), (180, 520), (260, 680), (500, 1160), (900, 1960)],
        20: [(100, 360), (300, 760), (500, 1160), (1100, 2360), (2100, 4360)],
    }
    expected = {
        condition: {
            level: (Fraction(calls[at][0]), Fraction(calls[at][1], 10**6))
            for level, calls in per_call.items()
        }
        for at, condition in enumerate(Condition)
    }
    assert {
        condition: {
            level: (cost.input_tokens, cost.dollars)
            for level, cost in by_level.items()
        }
        for condition, by_level in linear.costs["cheap"].items()
    } == expected
    assert {
        condition: {
            level: (cost.input_tokens, cost.dollars)
            for level, cost in by_level.items()
        }
        for condition, by_level in projected.per_task["cheap"].items()
    } == expected
    # 108 tasks at $4,680 and $9,000 a million.
    assert projected.evaluation["cheap"] == {
        8: Fraction(50544, 100_000),
        20: Fraction(972, 1000),
    }


def _ids(cell: Cell, index: int, subject: str = "bulk") -> tuple[str, ...]:
    """The custom ids of the Subject's five requests for the task."""

    unit = Unit(TaskPlace(cell, index), subject)

    return tuple(custom_id(unit, condition) for condition in Condition)


def _ended(
    batch_at: int,
    batch_id: str,
    ids: Sequence[str],
    ended: BatchStatus,
    cost: float | None,
) -> PooledBatch:
    """Bulk's batch that ended so in the pair, billed the cost if any."""

    billed = None if cost is None else BilledCost(cost, 1, 1, is_byok=False)

    return PooledBatch(
        batch_at, EndedBatch("bulk", batch_id, tuple(ids), ended, billed)
    )


# Bulk's call of 1,000 tokens in and 100 out: $0.50 and $40 a million, at
# half on the batch path, make $0.00225 of it.
BULK_CALL = Usage(1000, 100, cost=None)


@pytest.fixture
def billed() -> CostReport:
    """Bulk's batches over two pairs, the places of whose tasks coincide."""

    first = _read({(AT_8, 0, "bulk"): _same(BULK_CALL)})
    second = _read(
        {
            (AT_8, 0, "bulk"): _same(BULK_CALL),
            (AT_8, 1, "dear"): _same(BULK_CALL),
        }
    )
    read = replace(
        first,
        pairs=(
            *first.pairs,
            BatchRun(Path("/batches/more"), Path("/runs/more")),
        ),
        answers=(
            *first.answers,
            *(replace(answer, batch_at=1) for answer in second.answers),
        ),
    )
    ended = (
        # Its five calls priced at $0.01125.
        _ended(0, "b-1", _ids(AT_8, 0), BatchStatus.FINISHED, 0.009),
        # Billed for no answers.
        _ended(0, "b-2", _ids(AT_20, 0), BatchStatus.EXPIRED, 0.002),
        # Reported no cost, so its calls are priced in no ratio.
        _ended(1, "b-1", _ids(AT_8, 0)[:3], BatchStatus.FINISHED, None),
        # Two calls priced at $0.0045; ids no answer has add nothing.
        _ended(
            1,
            "b-3",
            (*_ids(AT_8, 0)[3:], *_ids(AT_20, 1)),
            BatchStatus.FINISHED,
            0.0045,
        ),
        _ended(1, "b-4", _ids(AT_20, 1), BatchStatus.CANCELLED, None),
    )

    return cost_report(CONFIG, read, _usages({}), ended)


def test_a_batch_path_subjects_billed_cost_is_set_against_its_priced(
    billed: CostReport,
) -> None:
    # Only batch-path Subjects have batches.
    assert billed.billed == {
        "bulk": BilledBatches(
            batches=5,
            billed_batches=2,
            billed=Fraction(135, 10_000),
            priced=Fraction(1575, 100_000),
            not_billed=2,
            unfinished=2,
            unfinished_billed=Fraction(2, 1000),
        )
    }
    assert billed.billed["bulk"].ratio == Fraction(6, 7)


def test_the_billed_table_gives_each_batch_path_subjects_batches(
    billed: CostReport,
) -> None:
    lines = cost_text(billed).splitlines()
    [title] = [at for at, line in enumerate(lines) if line.startswith("Billed")]

    assert [
        re.split(r" {2,}", line) for line in lines[title + 1 : title + 3]
    ] == [
        [
            "Subject",
            "batches",
            "billed",
            "priced",
            "billed/priced",
            "not billed",
            "unfinished",
            "billed, no answers",
        ],
        [
            "bulk",
            "5",
            "0.013500",
            "0.015750",
            "0.857",
            "2",
            "2",
            "0.002000",
        ],
    ]


def test_a_subject_with_no_batch_billed_has_no_ratio() -> None:
    report = _report(
        {(AT_8, 0, "bulk"): _same(BULK_CALL)},
        ended=[
            _ended(0, "b-1", _ids(AT_8, 0), BatchStatus.FINISHED, None),
            _ended(0, "b-2", _ids(AT_8, 0), BatchStatus.EXPIRED, 0.5),
        ],
    )

    assert report.billed["bulk"].priced == 0
    assert report.billed["bulk"].ratio is None


def test_a_batch_path_projection_is_scaled_by_its_finished_batches_billed() -> (
    None
):
    # Bulk's task at 8 sessions, index 0: 1,940 tokens in and 100 out over
    # its five calls, priced at $0.002485; billed three times that.
    tripled = _ended(0, "b-1", _ids(AT_8, 0), BatchStatus.FINISHED, 0.007455)
    unfinished = [
        _ended(0, "b-2", _ids(AT_8, 1), BatchStatus.EXPIRED, 1.0),
        _ended(0, "b-3", _ids(AT_20, 0), BatchStatus.FAILED, None),
        _ended(0, "b-4", _ids(AT_20, 0), BatchStatus.FINISHED, None),
    ]

    def bulk(ended: Sequence[PooledBatch]) -> Mapping[int, Fraction | None]:
        """Bulk's projected evaluation dollars at the levels measured."""

        report = _report(LINEAR, ended=ended)
        return projection(CONFIG, report, report.levels).evaluation["bulk"]

    # 108 tasks at half dear's prices: $2,485 and $3,025 a million, then
    # three times that.
    assert bulk(()) == {8: Fraction(13419, 50_000), 20: Fraction(3267, 10_000)}
    assert bulk([tripled, *unfinished]) == {
        8: Fraction(40257, 50_000),
        20: Fraction(9801, 10_000),
    }
    # An unfinished batch's cost, or a finished one's with none, is no cost
    # per task.
    assert bulk(unfinished) == {
        8: Fraction(13419, 50_000),
        20: Fraction(3267, 10_000),
    }


def _budget_lines(text: str) -> list[str]:
    """The text's lines from the one on the budget left."""

    lines = text.splitlines()
    starts = [at for at, line in enumerate(lines) if line.startswith("Budget")]

    return lines[starts[0] :]


def test_a_projected_total_over_the_budget_left_lists_the_subjects_shares(
    linear: CostReport,
) -> None:
    projected = projection(CONFIG, linear, linear.levels)

    text = projection_text(projected, budget_left=Fraction(3))

    # Evaluation: $1.47744 cheap, $1.19016 dear, $0.59508 bulk at half
    # dear's prices; render $0.0001 a session, 28 sessions, 108 times.
    assert _budget_lines(text) == [
        "Budget left: 3.00 dollars. The projected total, 3.57, is over it"
        " by 0.57. The Subjects' shares of the total, largest first, and"
        " the render's:",
        "Subject   dollars  share",
        "cheap        1.48  41.4%",
        "dear         1.19  33.4%",
        "bulk         0.60  16.7%",
        "(render)     0.30   8.5%",
    ]


def test_a_projected_total_within_the_budget_left_says_what_it_leaves(
    linear: CostReport,
) -> None:
    projected = projection(CONFIG, linear, linear.levels)

    text = projection_text(projected, budget_left=Fraction(4))

    assert _budget_lines(text) == [
        "Budget left: 4.00 dollars. The projected total, 3.57, is within it"
        " and leaves 0.43."
    ]
