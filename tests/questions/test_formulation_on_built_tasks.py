from dataclasses import replace

import pytest

from mbench.challenge.cue import CueForm
from mbench.challenge.spec import Mode, Status
from mbench.config import CueWeights
from mbench.core.regeneration_log import RegenerationLog
from mbench.questions.formulation import formulate
from mbench.startup import COMMITTED_CONFIG, Benchmark, load_benchmark
from mbench.task import task_parameters
from mbench.task_builder import Task, build_task
from tests.batches import SIMPLEST


@pytest.fixture(scope="module")
def benchmark() -> Benchmark:
    """The committed benchmark, on the finance pack."""

    return load_benchmark(COMMITTED_CONFIG)


@pytest.mark.parametrize("batch_seed", [1, 2, 3])
@pytest.mark.parametrize("hops", [0, 1])
@pytest.mark.parametrize("status", list(Status))
def test_a_latest_task_is_asked_about_the_pair_its_key_names(
    benchmark: Benchmark, status: Status, hops: int, batch_seed: int
) -> None:
    cell = replace(
        SIMPLEST, spec=replace(SIMPLEST.spec, status=status, hops=hops)
    )
    task = build_task(
        benchmark, task_parameters(batch_seed, cell, 0), RegenerationLog()
    )
    assert isinstance(task, Task)

    question = formulate(task.challenge.target_spec, benchmark.pack)

    assert question.question.startswith("What is ")
    assert question.asked == task.challenge.evaluation_key.asked


def _weighted(benchmark: Benchmark, weights: CueWeights) -> Benchmark:
    """The benchmark with its cue forms drawn by the weights."""

    config = benchmark.config
    return replace(
        benchmark,
        config=replace(
            config, challenge=replace(config.challenge, cue_weights=weights)
        ),
    )


def _dated_task(benchmark: Benchmark, batch_seed: int) -> Task:
    """The first task of the batch seed's dated cell of two versions."""

    cell = replace(
        SIMPLEST, spec=replace(SIMPLEST.spec, versions=2, mode=Mode.DATED)
    )
    task = build_task(
        benchmark, task_parameters(batch_seed, cell, 0), RegenerationLog()
    )
    assert isinstance(task, Task)

    return task


def test_a_date_cued_task_is_asked_in_the_month_and_year_of_its_cue(
    benchmark: Benchmark,
) -> None:
    # No event weighs, so a cue is an event only where no date names its
    # session: where another session shares its date.
    weights = CueWeights(event=0, coarse=1, exact=1, exact_share=0)
    dated = _weighted(benchmark, weights)
    forms = set()
    for batch_seed in range(1, 7):
        task = _dated_task(dated, batch_seed)
        cue = task.challenge.target_spec.cue
        assert cue is not None
        if cue.form not in {CueForm.COARSE, CueForm.EXACT}:
            continue
        forms.add(cue.form)

        question = formulate(task.challenge.target_spec, dated.pack)

        # Written by the C locale's month names, not the core's table.
        month_and_year = f"{cue.date:%B %Y}?"
        assert question.question.startswith("What was ")
        assert question.question.endswith(month_and_year)
        assert question.asked == task.challenge.evaluation_key.asked

    assert forms == {CueForm.COARSE, CueForm.EXACT}


def test_a_task_cued_by_another_entitys_event_is_asked_when_it_happened(
    benchmark: Benchmark,
) -> None:
    weights = CueWeights(event=1, coarse=0, exact=0, exact_share=0)
    evented = _weighted(benchmark, weights)
    worded = 0
    for batch_seed in range(1, 7):
        task = _dated_task(evented, batch_seed)
        cue = task.challenge.target_spec.cue
        assert cue is not None
        # An event_own cue is not worded yet.
        if cue.form is not CueForm.EVENT_OTHER:
            continue

        question = formulate(task.challenge.target_spec, evented.pack)

        assert question.question.startswith("What was ")
        assert " when the " in question.question
        assert question.asked == task.challenge.evaluation_key.asked
        worded += 1

    assert worded > 0
