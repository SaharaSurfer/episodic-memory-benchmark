from dataclasses import replace

import pytest

from mbench.challenge.construction import (
    Hop,
    LookalikeOrigin,
    RecipeName,
)
from mbench.challenge.cue import CueForm
from mbench.challenge.draw import DatedPosition
from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.config import Cell, load_config
from mbench.core.regeneration_log import RegenerationLog
from mbench.packs.finance.world import (
    HAS_CORRESPONDING_ACCOUNT,
    HAS_INTEREST_RATE,
    PAYMENT_CARD,
)
from mbench.packs.spec import Direction, LoadedPack
from mbench.scenario.key import ScenarioKey
from mbench.startup import COMMITTED_CONFIG, Benchmark
from mbench.task import TaskParameters, task_parameters
from mbench.task_builder import Task, build_task

# The worked example's cell: a dated version of a four-version chain,
# reached through one link, with two lookalikes of the named entity
# competing.
WORKED_EXAMPLE = ChallengeSpec(
    versions=4, mode=Mode.DATED, lures=2, status=Status.ANSWERABLE, hops=1
)
# Twelve sessions, as the worked example runs; the seeds are fixed and
# everything else is drawn from them.
WORKED_EXAMPLE_TASK = TaskParameters(
    ScenarioKey(1, num_sessions=12), WORKED_EXAMPLE, task_seed=5
)

# The command's seed: `mbench challenge --seed 0` builds the same tasks.
BATCH_SEED = 0


@pytest.fixture(scope="module")
def benchmark(loaded: LoadedPack) -> Benchmark:
    """The committed config, with the finance pack it names."""

    return Benchmark(load_config(COMMITTED_CONFIG), loaded)


def _built(benchmark: Benchmark, parameters: TaskParameters) -> Task:
    """The task the parameters build, failing if it is left unfilled."""

    task = build_task(benchmark, parameters, RegenerationLog())
    assert isinstance(task, Task), task

    return task


# The same cell under each status, at the grid's first num_sessions level,
# from the command's task seeds.
@pytest.mark.parametrize("status", list(Status), ids=str)
def test_the_fixed_batch_builds_the_worked_examples_cell_under_every_status(
    benchmark: Benchmark, status: Status
) -> None:
    sessions = benchmark.config.grid.num_sessions[0]
    cell = Cell(sessions, replace(WORKED_EXAMPLE, status=status))

    task = _built(benchmark, task_parameters(BATCH_SEED, cell, 0))

    key = task.challenge.evaluation_key
    assert key.status is status
    # One value, a contested set of two, or none.
    if status is Status.ANSWERABLE:
        assert key.gold is not None
        assert not isinstance(key.gold, frozenset)
    elif status is Status.CONFLICTING:
        assert isinstance(key.gold, frozenset)
        assert len(key.gold) == 2
    else:
        assert key.gold is None
        assert key.named is None


def test_the_worked_examples_cell_builds_with_its_shape(
    benchmark: Benchmark,
) -> None:
    challenge = _built(benchmark, WORKED_EXAMPLE_TASK).challenge

    key = challenge.evaluation_key
    selector = challenge.target_spec.selector
    # A credit card named, the APR asked of the account it draws on.
    assert selector.anchor.type == PAYMENT_CARD
    assert selector.path == (Hop(HAS_CORRESPONDING_ACCOUNT, Direction.FORWARD),)
    assert selector.relation == HAS_INTEREST_RATE
    # Four versions on the held pair, the asked one a middle version.
    assert len(key.other_versions) + 1 == WORKED_EXAMPLE.versions
    assert key.version_asked == 3
    assert key.covariates.dated_position is DatedPosition.MIDDLE
    # Two injected lures, each a fresh holder: no intent issues a credit
    # card onto an existing card account, so the shape check disables the
    # far holder for it.
    assert [
        (lookalike.origin, lookalike.recipe)
        for lookalike in key.lookalikes
        if lookalike.lure
    ] == [(LookalikeOrigin.INJECTED, RecipeName.LURE_FRESH_HOLDER)] * 2
    # A dated cue naming another entity's event.
    cue = challenge.target_spec.cue
    assert cue is not None
    assert cue.form is CueForm.EVENT_OTHER
    assert key.cue_form is CueForm.EVENT_OTHER
    # The evidence is the gold node's session and the hop link's.
    assert len(key.evidence) == 2
