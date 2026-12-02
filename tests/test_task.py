from dataclasses import replace

import pytest

from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.config import Cell
from mbench.core.records.seeds import fork_seed
from mbench.scenario.key import ScenarioKey
from mbench.task import TaskParameters, seeded_task, task_on, task_parameters


def _spec() -> ChallengeSpec:
    return ChallengeSpec(
        versions=4,
        mode=Mode.DATED,
        lures=2,
        status=Status.ANSWERABLE,
        hops=1,
    )


def _parameters() -> TaskParameters:
    return TaskParameters(
        key=ScenarioKey(seed=3, num_sessions=8),
        spec=_spec(),
        task_seed=11,
    )


# One value in a set: equal, and hashed alike.
def test_challenge_specs_with_equal_fields_are_one_value() -> None:
    assert len({_spec(), _spec()}) == 1


def test_task_parameters_with_equal_fields_are_one_value() -> None:
    assert len({_parameters(), _parameters()}) == 1


CELL = Cell(num_sessions=8, spec=_spec())
OTHER_CELL = Cell(num_sessions=8, spec=replace(_spec(), lures=1))


def test_a_tasks_parameters_hold_its_cell() -> None:
    parameters = task_parameters(0, CELL, 0)

    assert parameters.cell == CELL


def test_equal_seed_cell_and_index_give_equal_parameters() -> None:
    assert task_parameters(5, CELL, 2) == task_parameters(5, CELL, 2)


# Each task starts on a history of its own, so no two tasks, in one cell or
# two, share a backbone.
@pytest.mark.parametrize(
    "other",
    [(6, CELL, 2), (5, OTHER_CELL, 2), (5, CELL, 3)],
    ids=["seed", "cell", "index"],
)
def test_the_task_seed_and_first_backbone_follow_the_seed_cell_and_index(
    other: tuple[int, Cell, int],
) -> None:
    parameters, others = task_parameters(5, CELL, 2), task_parameters(*other)

    assert parameters.task_seed != others.task_seed
    assert parameters.key != others.key


def test_a_seeded_task_holds_its_cell_and_task_seed() -> None:
    parameters = seeded_task(CELL, 9)

    assert parameters.cell == CELL
    assert parameters.task_seed == 9


def test_a_batch_task_is_the_seeded_task_of_its_task_seed() -> None:
    parameters = task_parameters(5, CELL, 2)

    assert seeded_task(CELL, parameters.task_seed) == parameters


def test_the_first_backbone_follows_the_task_seed() -> None:
    assert seeded_task(CELL, 9).key != seeded_task(CELL, 10).key


def test_a_task_on_a_backbone_holds_its_key_cell_and_task_seed() -> None:
    assert task_on(CELL, 4, 9) == TaskParameters(
        ScenarioKey(4, CELL.num_sessions), CELL.spec, 9
    )


def test_a_seeded_task_is_on_the_backbone_forked_from_its_task_seed() -> None:
    assert seeded_task(CELL, 9) == task_on(CELL, fork_seed(9, "scenario"), 9)


# Pinned values: a change to how a batch derives its seeds changes every
# batch's tasks, which equal-input comparisons cannot see.
def test_a_batch_tasks_parameters_keep_their_values() -> None:
    assert task_parameters(5, CELL, 2) == TaskParameters(
        ScenarioKey(9075054618823479939, CELL.num_sessions),
        CELL.spec,
        15657738182151470086,
    )
