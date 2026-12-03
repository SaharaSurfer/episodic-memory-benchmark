import json
from decimal import Decimal
from fractions import Fraction

import pytest

from mbench.challenge.construction import EvaluationKey
from mbench.core.regeneration_log import RegenerationLog
from mbench.core.values.calendar_date import CalendarDate
from mbench.core.values.protocol import ValueClass, payload_type
from mbench.core.values.rendering import (
    said_date,
    session_label,
    stored_string,
)
from mbench.evaluation.scoring import AnswerClass, ElementLabel, Score, score
from mbench.startup import COMMITTED_CONFIG, Benchmark, load_benchmark
from mbench.task import task_parameters
from mbench.task_builder import Task, build_task
from tests.rendering.built_tasks import BATCH_SEED, PLACES


@pytest.fixture(scope="module")
def benchmark() -> Benchmark:
    """The committed benchmark, on the finance pack."""

    return load_benchmark(COMMITTED_CONFIG)


def _key(benchmark: Benchmark, place: str) -> EvaluationKey:
    """The evaluation key of the task built at one of the named places."""

    built = PLACES[place]
    task = build_task(
        benchmark,
        task_parameters(BATCH_SEED, built.cell, built.index),
        RegenerationLog(),
    )
    assert isinstance(task, Task)

    return task.challenge.evaluation_key


def _answer_form(value: ValueClass) -> str:
    """One value as an answer writes it: a number, else a string."""

    if isinstance(value, CalendarDate):
        return json.dumps(said_date(value.payload))
    # A decimal payload is a JSON number, written with its trailing zeros.
    if payload_type(type(value)) is Decimal:
        return stored_string(value)

    return json.dumps(stored_string(value))


def _gold_output(key: EvaluationKey) -> str:
    """An output giving the key's gold and citing its evidence."""

    if key.gold is None:
        answer = "null"
    elif isinstance(key.gold, frozenset):
        answer = f"[{', '.join(_answer_form(side) for side in key.gold)}]"
    else:
        answer = _answer_form(key.gold)
    sessions = json.dumps([session_label(index) for index in key.evidence])

    return f'{{"answer": {answer}, "sessions": {sessions}}}'


@pytest.mark.parametrize(
    ("place", "labels", "evidence"),
    [
        # At hops 1: gold written in S-01, said again in S-02; the link
        # said in S-04.
        ("answerable-dated-hop-lures", (), {1, 2, 4}),
        # At hops 0: the conflict's session alone.
        ("conflicting", (ElementLabel.GOLD, ElementLabel.GOLD), {3}),
    ],
)
def test_a_built_tasks_gold_citing_its_evidence_is_correct_and_supported(
    benchmark: Benchmark,
    place: str,
    labels: tuple[ElementLabel, ...],
    evidence: set[int],
) -> None:
    key = _key(benchmark, place)

    assert score(_gold_output(key), key, benchmark.pack) == Score(
        AnswerClass.CORRECT,
        labels=labels,
        cited=frozenset(evidence),
        support=1,
        precision=Fraction(1),
    )


def test_a_built_absent_tasks_null_is_correct_with_no_citation_measures(
    benchmark: Benchmark,
) -> None:
    key = _key(benchmark, "absent-dated-hop-lures")

    assert score(_gold_output(key), key, benchmark.pack) == Score(
        AnswerClass.CORRECT
    )
