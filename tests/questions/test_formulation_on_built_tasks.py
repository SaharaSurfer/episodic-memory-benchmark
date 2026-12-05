import itertools
import re
from dataclasses import replace

import pytest

from mbench.challenge.cue import CueForm, DatedCue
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


def _dated_task(
    benchmark: Benchmark, batch_seed: int, status: Status = Status.ANSWERABLE
) -> Task:
    """The first task of the batch seed's dated cell of two versions."""

    spec = replace(SIMPLEST.spec, versions=2, mode=Mode.DATED, status=status)
    cell = replace(SIMPLEST, spec=spec)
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


# Each cue's shape, the same under every status: one differing would tell
# a Subject the status. An own write is an INIT or a value update, which
# take two shapes; every cell here is at hops 0, so an INIT's referent is
# "it".
_DATE = r"\d{1,2} [A-Z][a-z]+ \d{4}"
_SHAPES = {
    "coarse": re.compile(
        r"What was .+ in the conversation in [A-Z][a-z]+ \d{4}\?"
    ),
    "exact": re.compile(rf"What was .+ as of {_DATE}\?"),
    "event_other": re.compile(r"What was .+ when the .+\?"),
    "own INIT": re.compile(r"What was .+ when it [a-z ]+\?"),
    "own update": re.compile(r"What was .+ changed to\?"),
}


def _shape(cue: DatedCue) -> str:
    """The name of the shape a question on the cue takes."""

    if cue.form is not CueForm.EVENT_OWN:
        return cue.form.value

    assert cue.event is not None

    return "own INIT" if cue.event.relation is None else "own update"


def test_a_dated_task_of_every_cue_form_and_status_is_asked_in_its_shape(
    benchmark: Benchmark,
) -> None:
    # Events alone, then dates alone, so every form is drawn in a few seeds.
    weightings = (
        CueWeights(event=1, coarse=0, exact=0, exact_share=0),
        CueWeights(event=0, coarse=1, exact=1, exact_share=0),
    )
    shapes = set()
    for weights, status, batch_seed in itertools.product(
        weightings, Status, range(1, 7)
    ):
        weighted = _weighted(benchmark, weights)
        task = _dated_task(weighted, batch_seed, status)
        cue = task.challenge.target_spec.cue
        assert cue is not None

        question = formulate(task.challenge.target_spec, weighted.pack)

        assert _SHAPES[_shape(cue)].fullmatch(question.question)
        assert question.asked == task.challenge.evaluation_key.asked
        shapes.add((status, _shape(cue)))

    # An own write under absent too, where "it" never names the source lure.
    assert {shape for _, shape in shapes} == set(_SHAPES)
    assert (Status.ABSENT, "own INIT") in shapes
