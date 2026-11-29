from enum import StrEnum, auto

import pytest

from mbench.challenge.construction import (
    ConstructionReport,
    FilterReason,
    Stratum,
)
from mbench.challenge.draw import DatedPosition, EvidencePosition
from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.challenge_report import (
    CellBlock,
    TaskReports,
    challenge_report,
    render,
)
from mbench.config import Cell
from mbench.core.regeneration_log import (
    Level,
    Outcome,
    RegenerationLog,
    RegenerationRecord,
    Stage,
)
from mbench.scenario.key import ScenarioKey
from mbench.task import TaskParameters
from mbench.task_builder import RedrawReason

ONE_VERSION = ChallengeSpec(
    versions=1,
    mode=Mode.LATEST,
    lures=0,
    status=Status.ANSWERABLE,
    hops=0,
)
TWO_VERSIONS = ChallengeSpec(
    versions=2,
    mode=Mode.LATEST,
    lures=0,
    status=Status.ANSWERABLE,
    hops=0,
)


class PlacementReason(StrEnum):
    """A placement retry's reason, as challenge construction will log one."""

    SESSION_FULL = auto()


STRATUM = Stratum("TELESCOPE", "magnification", EvidencePosition.LAST)


def _task(spec: ChallengeSpec, index: int) -> TaskParameters:
    return TaskParameters(ScenarioKey(index, 8), spec, task_seed=index)


def _built(candidates: int, no_injection: int) -> ConstructionReport:
    return ConstructionReport(
        candidates=candidates,
        refusals={},
        no_injection=no_injection,
        stratum=STRATUM,
        span=30,
        dated_position=DatedPosition.LAST,
    )


def _failed(candidates: int, **refusals: int) -> ConstructionReport:
    return ConstructionReport(
        candidates=candidates,
        refusals={FilterReason(name): n for name, n in refusals.items()},
        no_injection=0,
        stratum=None,
        span=None,
        dated_position=None,
    )


def _redraw(
    task: TaskParameters, outcome: Outcome
) -> RegenerationRecord[TaskParameters]:
    return RegenerationRecord(
        task=task,
        stage=Stage.TASK_BUILDER,
        level=Level.BACKBONE,
        reason=RedrawReason.NO_CANDIDATE_LEFT,
        outcome=outcome,
        changes_content=True,
    )


# Two cells: the first has a task built on its first backbone, one built on
# its second and one unfilled at a cap of 3; the second has one built task.
FIRST, SECOND, THIRD = (_task(ONE_VERSION, index) for index in range(3))
OTHER = _task(TWO_VERSIONS, 0)

BATCH: list[TaskReports] = [
    (FIRST, (_built(5, 2),)),
    (
        SECOND,
        (_failed(4, too_many_versions=4), _built(6, 1)),
    ),
    (
        THIRD,
        (
            _failed(3, not_askable=1, too_many_versions=2),
            _failed(2, too_many_versions=2),
            _failed(1, gold_repeats_version=1),
        ),
    ),
    (OTHER, (_built(7, 3),)),
]


def _log() -> RegenerationLog[TaskParameters]:
    log = RegenerationLog[TaskParameters]()

    log.add(_redraw(SECOND, Outcome.SUCCEEDED))
    log.add(_redraw(THIRD, Outcome.FAILED))
    log.add(_redraw(THIRD, Outcome.FAILED))
    # Placement's retries share the log, and are no backbone redraws.
    log.add(
        RegenerationRecord(
            task=OTHER,
            stage=Stage.CHALLENGE_CONSTRUCTION,
            level=Level.TARGET,
            reason=PlacementReason.SESSION_FULL,
            outcome=Outcome.SUCCEEDED,
            changes_content=True,
        )
    )

    return log


def test_a_hand_made_batch_gives_one_block_per_cell_in_batch_order() -> None:
    report = challenge_report(BATCH, _log())

    assert list(report.cells) == [Cell(8, ONE_VERSION), Cell(8, TWO_VERSIONS)]
    assert report.cells == {
        Cell(8, ONE_VERSION): CellBlock(
            tasks=3,
            unfilled=1,
            backbone_draws=6,
            redraws={Outcome.SUCCEEDED: 1, Outcome.FAILED: 2},
            candidates=21,
            refusals={
                FilterReason.NOT_ASKABLE: 1,
                FilterReason.TOO_MANY_VERSIONS: 8,
                FilterReason.GOLD_REPEATS_VERSION: 1,
            },
            no_injection=3,
        ),
        Cell(8, TWO_VERSIONS): CellBlock(
            tasks=1,
            unfilled=0,
            backbone_draws=1,
            redraws={Outcome.SUCCEEDED: 0, Outcome.FAILED: 0},
            candidates=7,
            refusals={},
            no_injection=3,
        ),
    }


def test_a_hand_made_batch_prints_the_expected_lines() -> None:
    text = render(challenge_report(BATCH, _log()))

    assert text == (
        "Challenge report: 4 tasks in 2 cells\n"
        "\n"
        "num_sessions 8, versions 1, latest, lures 0, answerable, hops 0\n"
        "  tasks: 3, unfilled 1\n"
        "  backbone draws: 6, redrawn 3 (1 succeeded, 2 failed)\n"
        "  candidates: 21\n"
        "  refused: not_askable 1, too_many_versions 8,"
        " gold_repeats_version 1\n"
        "  no injection needed: 3\n"
        "\n"
        "num_sessions 8, versions 2, latest, lures 0, answerable, hops 0\n"
        "  tasks: 1, unfilled 0\n"
        "  backbone draws: 1, redrawn 0\n"
        "  candidates: 7\n"
        "  refused: (none)\n"
        "  no injection needed: 3\n"
    )


def test_a_conflicting_cell_has_no_no_injection_count_by_construction() -> None:
    conflicting = ChallengeSpec(
        versions=1,
        mode=Mode.LATEST,
        lures=0,
        status=Status.CONFLICTING,
        hops=0,
    )
    batch: list[TaskReports] = [(_task(conflicting, 0), (_built(5, 0),))]

    report = challenge_report(batch, RegenerationLog[TaskParameters]())

    assert report.cells[Cell(8, conflicting)].no_injection is None
    assert "  no injection needed: n/a, by construction\n" in render(report)


def test_a_redraw_of_a_task_outside_the_batch_is_refused() -> None:
    log = _log()
    log.add(_redraw(_task(ONE_VERSION, 9), Outcome.FAILED))

    with pytest.raises(ValueError, match="not in the batch"):
        challenge_report(BATCH, log)


def test_an_empty_batch_prints_its_heading_alone() -> None:
    report = challenge_report([], RegenerationLog[TaskParameters]())

    assert render(report) == "Challenge report: 0 tasks in 0 cells\n"
