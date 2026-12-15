import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from mbench.config import Cell
from mbench.core.llm_client.client import LlmResponse, Usage
from mbench.evaluation.conditions import Condition
from mbench.evaluation.cost_report import (
    Calls,
    LevelCost,
    cost_report,
    cost_text,
)
from mbench.evaluation.evaluation_config import (
    CallPath,
    EvaluationConfig,
    StoppingRule,
    SubjectSettings,
)
from mbench.evaluation.round_report import BatchRun
from mbench.evaluation.run import (
    AnswerRecord,
    Unit,
    answer_file_text,
    answer_path,
)
from mbench.evaluation.scoring import AnswerClass, Score
from mbench.task import BatchParameters, TaskPlace
from mbench.written_form import written_form
from tests.batches import SIMPLEST, metadata_batch

AT_8 = SIMPLEST
AT_20 = replace(SIMPLEST, num_sessions=20)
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


@pytest.fixture
def batch(tmp_path: Path) -> Path:
    """A complete batch of one cell at each of two levels, two tasks each."""

    return metadata_batch(tmp_path / "batch", BATCH)


def _run(
    path: Path, answered: Mapping[tuple[Cell, int, str], Sequence[Usage]]
) -> Path:
    """A run of the batch: each unit's five usages in condition order."""

    path.mkdir()
    (path / "run.json").write_text(json.dumps(written_form(BATCH)))

    for (cell, index, subject), usages in answered.items():
        records = [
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
            )
            for condition, usage in zip(Condition, usages, strict=True)
        ]
        answers = answer_path(path, Unit(TaskPlace(cell, index), subject))
        answers.parent.mkdir(parents=True, exist_ok=True)
        answers.write_text(answer_file_text(records), encoding="utf-8")

    return path


def _same(usage: Usage) -> tuple[Usage, ...]:
    """The usage under every condition."""

    return (usage,) * len(Condition)


NO_ANSWERS = LevelCost(
    tasks=0,
    input_tokens=None,
    output_tokens=None,
    reasoning_tokens=None,
    reasoning_reported=0,
    context_tokens=None,
    dollars=None,
)


def test_each_level_has_the_means_over_its_tasks(
    batch: Path, tmp_path: Path
) -> None:
    run = _run(
        tmp_path / "run",
        {
            (AT_8, 0, "cheap"): _same(
                Usage(100, 10, cost=0.001, reasoning_tokens=4)
            ),
            (AT_8, 1, "cheap"): _same(Usage(201, 30, cost=0.003)),
            (AT_20, 0, "cheap"): _same(
                Usage(900, 50, cost=0.02, reasoning_tokens=9)
            ),
        },
    )

    costs = cost_report(CONFIG, [BatchRun(batch, run)]).costs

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


def test_context_tokens_are_the_input_beyond_closed_books_on_the_task(
    batch: Path, tmp_path: Path
) -> None:
    run = _run(
        tmp_path / "run",
        {
            (AT_8, 0, "cheap"): tuple(
                Usage(input_tokens, 5, cost=0.0)
                for input_tokens in (100, 300, 500, 1100, 2100)
            ),
            (AT_8, 1, "cheap"): tuple(
                Usage(input_tokens, 5, cost=0.0)
                for input_tokens in (140, 320, 560, 1240, 2141)
            ),
        },
    )

    costs = cost_report(CONFIG, [BatchRun(batch, run)]).costs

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


def test_a_call_reporting_no_cost_is_priced_from_the_config_and_counted(
    batch: Path, tmp_path: Path
) -> None:
    unpriced = Usage(1000, 500, cost=None, reasoning_tokens=200)
    run = _run(
        tmp_path / "run",
        {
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
        },
    )

    report = cost_report(CONFIG, [BatchRun(batch, run)])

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


def test_a_call_reporting_no_usage_is_left_out_of_the_means_and_counted(
    batch: Path, tmp_path: Path
) -> None:
    # A response without usage is read back as nothing used and no cost.
    nothing = Usage(0, 0, cost=None)
    run = _run(
        tmp_path / "run",
        {
            (AT_8, 0, "cheap"): (
                nothing,
                *_same(Usage(1000, 10, cost=0.5))[1:],
            ),
            (AT_8, 1, "cheap"): (
                Usage(100, 10, cost=0.25),
                *_same(Usage(400, 10, cost=0.75))[1:],
            ),
        },
    )

    report = cost_report(CONFIG, [BatchRun(batch, run)])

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


def test_the_text_says_how_many_tasks_reasoning_is_over_where_some_lack_it(
    batch: Path, tmp_path: Path
) -> None:
    run = _run(
        tmp_path / "run",
        {
            (AT_8, 0, "cheap"): _same(
                Usage(100, 10, cost=0.001, reasoning_tokens=4)
            ),
            (AT_8, 1, "cheap"): _same(Usage(200, 30, cost=0.003)),
            (AT_20, 0, "cheap"): _same(
                Usage(900, 50, cost=0.02, reasoning_tokens=9)
            ),
        },
    )

    text = cost_text(cost_report(CONFIG, [BatchRun(batch, run)]))

    lines = text.splitlines()
    assert [
        line for line in lines if line.startswith("cheap    graph_full")
    ] == [
        "cheap    graph_full                  8      2  150.0    20.0"
        "  4.0 (1/2)      0.0  0.002000",
        "cheap    graph_full                 20      1  900.0    50.0"
        "        9.0      0.0  0.020000",
    ]
