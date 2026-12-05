from dataclasses import replace

import pytest

from mbench.challenge.spec import Status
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
