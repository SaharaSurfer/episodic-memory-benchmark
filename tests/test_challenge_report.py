from dataclasses import replace
from enum import Enum
from pathlib import Path

import pytest

from mbench.challenge.construction import (
    ConflictStep,
    ConstructionReport,
    Decoy,
    FilterReason,
    Lookalike,
    LookalikeOrigin,
    PlacementRefusal,
    RecipeName,
    SlotKind,
    Stratum,
    TargetFailure,
)
from mbench.challenge.cue import CueForm
from mbench.challenge.draw import DatedPosition, EvidencePosition
from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.challenge_report import (
    BUILT_LABELS,
    TaskReports,
    challenge_report,
    render,
)
from mbench.config import Cell
from mbench.core.records.ids import NodeId
from mbench.core.regeneration_log import (
    Level,
    Outcome,
    RegenerationLog,
    RegenerationRecord,
    Retry,
    Stage,
)
from mbench.scenario.key import ScenarioKey
from mbench.startup import load_benchmark
from mbench.task import BatchParameters, TaskParameters
from mbench.task_builder import RedrawReason, build_batch
from tests.benchmark_config import write_config

ONE_VERSION = ChallengeSpec(
    versions=1,
    mode=Mode.LATEST,
    lures=0,
    status=Status.ANSWERABLE,
    hops=0,
)
TWO_VERSIONS = ChallengeSpec(
    versions=2,
    mode=Mode.DATED,
    lures=1,
    status=Status.ANSWERABLE,
    hops=0,
)


MAGNIFICATION = Stratum("TELESCOPE", "magnification", EvidencePosition.LAST)
FOCUS = Stratum("TELESCOPE", "focus", EvidencePosition.FIRST)


def _task(spec: ChallengeSpec, index: int) -> TaskParameters:
    return TaskParameters(ScenarioKey(index, 8), spec, task_seed=index)


def _retry(
    level: Level, reason: Enum, outcome: Outcome = Outcome.FAILED
) -> Retry:
    return Retry(
        Stage.CHALLENGE_CONSTRUCTION,
        level,
        reason,
        outcome,
        changes_content=True,
    )


def _lure(recipe: RecipeName | None) -> Lookalike:
    origin = (
        LookalikeOrigin.BACKBONE if recipe is None else LookalikeOrigin.INJECTED
    )
    return Lookalike(
        NodeId("lure"), origin, lure=True, end=NodeId("lure"), recipe=recipe
    )


def _built(candidates: int, no_injection: int) -> ConstructionReport:
    return ConstructionReport(
        candidates=candidates,
        refusals={},
        no_injection=no_injection,
        stratum=MAGNIFICATION,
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
        retry=Retry(
            stage=Stage.TASK_BUILDER,
            level=Level.BACKBONE,
            reason=RedrawReason.NO_CANDIDATE_LEFT,
            outcome=outcome,
            changes_content=True,
        ),
    )


# Two cells: the first has a task built on its first backbone, one built on
# its second and one unfilled at a cap of 3; the second has one built task.
FIRST, SECOND, THIRD = (_task(ONE_VERSION, index) for index in range(3))
OTHER = _task(TWO_VERSIONS, 0)

# Built after one restart, with one empty update slot, 2 of 20 disclosures
# injected, a backbone lure and a non-lure lookalike, and a decoy conflict
# on the asked relation beside an agreeing decoy drawn as itself.
FIRST_BUILT = replace(
    _built(5, 2),
    placement_refusals={
        PlacementRefusal.READ_WINDOW: 1,
        PlacementRefusal.PREDICATE: 1,
    },
    retries=(
        _retry(Level.SESSION, PlacementRefusal.READ_WINDOW),
        _retry(Level.SESSION, PlacementRefusal.PREDICATE, Outcome.SUCCEEDED),
        _retry(Level.TARGET, TargetFailure.PLACEMENT_FAILED, Outcome.SUCCEEDED),
    ),
    restarts=(1,),
    empty_slots={SlotKind.UPDATE: 1},
    disclosures=20,
    injected_disclosures=2,
    lookalikes=(
        _lure(None),
        Lookalike(
            NodeId("near"), LookalikeOrigin.BACKBONE, lure=False, end=None
        ),
    ),
    decoys=(
        Decoy(
            RecipeName.CONFLICT,
            SlotKind.DOUBLE_DISCLOSURE,
            placed=True,
            step=ConflictStep.ASKED_RELATION,
        ),
        Decoy(
            RecipeName.AGREEING_DECOY, SlotKind.DOUBLE_DISCLOSURE, placed=True
        ),
    ),
)
# A draw with one candidate past the filter, placed twice and given up: its
# first run moved off a session for its read window, and its restart's last
# step found no legal session, which no session retry records.
SECOND_FAILED = replace(
    _failed(4, too_many_versions=3),
    placement_refusals={
        PlacementRefusal.READ_WINDOW: 1,
        PlacementRefusal.NO_LEGAL_SESSION: 1,
    },
    retries=(
        _retry(Level.SESSION, PlacementRefusal.READ_WINDOW),
        _retry(Level.TARGET, TargetFailure.PLACEMENT_FAILED),
        _retry(Level.TARGET, TargetFailure.NO_RESTART_LEFT),
    ),
    restarts=(1,),
)
# Built with no retry, two empty INIT slots, 3 of 10 disclosures injected,
# an injected lure, and decoy conflicts at the two later steps, the last
# left unplaced and so not counted.
SECOND_BUILT = replace(
    _built(6, 1),
    stratum=FOCUS,
    restarts=(0,),
    empty_slots={SlotKind.INIT: 2},
    disclosures=10,
    injected_disclosures=3,
    lookalikes=(_lure(RecipeName.LURE_FRESH_HOLDER),),
    decoys=(
        Decoy(
            RecipeName.CONFLICT,
            SlotKind.DOUBLE_DISCLOSURE,
            placed=True,
            step=ConflictStep.ANY_FAR_PAIR,
        ),
        Decoy(
            RecipeName.CONFLICT,
            SlotKind.DOUBLE_DISCLOSURE,
            placed=True,
            step=ConflictStep.AGREEING,
        ),
        Decoy(RecipeName.CONFLICT, SlotKind.DOUBLE_DISCLOSURE, placed=False),
    ),
)
# Dated, built with the exact cue form and nothing injected.
OTHER_BUILT = replace(
    _built(7, 3), cue_form=CueForm.EXACT, restarts=(0,), disclosures=12
)

# The levels the build pass retries at, the report's ladder in its order.
BUILD_LADDER = (Level.SESSION, Level.BINDING, Level.TARGET, Level.BACKBONE)

BATCH: list[TaskReports] = [
    (FIRST, (FIRST_BUILT,)),
    (SECOND, (SECOND_FAILED, SECOND_BUILT)),
    (
        THIRD,
        (
            _failed(3, not_askable=1, too_many_versions=2),
            _failed(2, too_many_versions=2),
            _failed(1, gold_repeats_version=1),
        ),
    ),
    (OTHER, (OTHER_BUILT,)),
]


def _log() -> RegenerationLog[TaskParameters]:
    log = RegenerationLog[TaskParameters]()

    log.add(_redraw(SECOND, Outcome.SUCCEEDED))
    log.add(_redraw(THIRD, Outcome.FAILED))
    log.add(_redraw(THIRD, Outcome.FAILED))

    return log


def test_a_hand_made_batch_prints_the_expected_lines() -> None:
    text = render(challenge_report(BATCH, _log()))

    assert text == (
        "Challenge report: 4 tasks in 2 cells\n"
        "\n"
        "num_sessions 8, versions 1, latest, lures 0, answerable, hops 0\n"
        "  tasks: 3, unfilled 1\n"
        "  backbone draws: 6, redrawn 3 (1 succeeded, 2 failed)\n"
        "  candidates: 21\n"
        "  refused: not_askable 1, too_many_versions 7,"
        " gold_repeats_version 1\n"
        "  no injection needed: 3\n"
        "  ladder, session: 3 (read_window 2, predicate 1)\n"
        "  ladder, binding: 0\n"
        "  ladder, target: 3 (placement_failed 2, no_restart_left 1)\n"
        "  ladder, backbone: 3 (no_candidate_left 3)\n"
        "  placement refused: no_legal_session 1, read_window 2,"
        " predicate 1\n"
        "  restarts per target tried: 0 x1, 1 x2\n"
        "  empty decoy slots: update 1, init 2, double_disclosure 0\n"
        "  A's share of disclosures: mean 0.200, range 0.100 to 0.300\n"
        "  cue forms: n/a, latest mode\n"
        "  evidence positions: first 1, middle 0, last 1;"
        " uniform target 0.67 each\n"
        "  relations: TELESCOPE.magnification 1, TELESCOPE.focus 1\n"
        "  lure recipes: backbone 1, lure_fresh_holder 1\n"
        "  decoy conflict steps: asked_relation 1, any_far_pair 1,"
        " agreeing 1\n"
        "\n"
        "num_sessions 8, versions 2, dated, lures 1, answerable, hops 0\n"
        "  tasks: 1, unfilled 0\n"
        "  backbone draws: 1, redrawn 0\n"
        "  candidates: 7\n"
        "  refused: (none)\n"
        "  no injection needed: 3\n"
        "  ladder, session: 0\n"
        "  ladder, binding: 0\n"
        "  ladder, target: 0\n"
        "  ladder, backbone: 0\n"
        "  placement refused: (none)\n"
        "  restarts per target tried: 0 x1\n"
        "  empty decoy slots: update 0, init 0, double_disclosure 0\n"
        "  A's share of disclosures: mean 0.000, range 0.000 to 0.000\n"
        "  cue forms: event_own 0, event_other 0, coarse 0, exact 1\n"
        "  evidence positions: first 0, middle 0, last 1;"
        " uniform target 0.33 each\n"
        "  relations: TELESCOPE.magnification 1\n"
        "  lure recipes: (none)\n"
        "  decoy conflict steps: asked_relation 0, any_far_pair 0,"
        " agreeing 0\n"
    )


def test_a_cell_with_no_built_task_prints_its_block_without_dividing() -> None:
    unfilled = _task(TWO_VERSIONS, 0)
    batch: list[TaskReports] = [
        (unfilled, (_failed(2, too_many_versions=2),)),
    ]

    text = render(challenge_report(batch, RegenerationLog[TaskParameters]()))

    assert "  refused: too_many_versions 2\n" in text
    assert "  restarts per target tried: (none tried)\n" in text
    for label in BUILT_LABELS:
        assert f"  {label}: n/a, nothing built\n" in text


def test_a_built_cell_with_no_disclosure_has_no_share() -> None:
    batch: list[TaskReports] = [(OTHER, (replace(OTHER_BUILT, disclosures=0),))]

    report = challenge_report(batch, RegenerationLog[TaskParameters]())

    assert report.cells[Cell(8, TWO_VERSIONS)].share is None
    text = render(report)
    assert "  A's share of disclosures: n/a, no disclosure built\n" in text


def test_a_conflicting_cell_has_no_no_injection_count_by_construction() -> None:
    conflicting = replace(ONE_VERSION, status=Status.CONFLICTING)
    batch: list[TaskReports] = [(_task(conflicting, 0), (_built(5, 0),))]

    report = challenge_report(batch, RegenerationLog[TaskParameters]())

    assert report.cells[Cell(8, conflicting)].no_injection is None
    assert "  no injection needed: n/a, by construction\n" in render(report)


# Construction's retries reach the log too, through the task builder; the
# report reads them from the construction reports alone, so a record of one
# in the log counts neither as a redraw nor on the ladder.
def test_construction_records_in_the_log_are_ignored() -> None:
    log = RegenerationLog[TaskParameters]()
    log.add(
        RegenerationRecord(
            task=OTHER,
            retry=Retry(
                stage=Stage.CHALLENGE_CONSTRUCTION,
                level=Level.TARGET,
                reason=TargetFailure.PLACEMENT_FAILED,
                outcome=Outcome.SUCCEEDED,
                changes_content=True,
            ),
        )
    )

    report = challenge_report([(OTHER, (OTHER_BUILT,))], log)

    block = report.cells[Cell(8, TWO_VERSIONS)]
    assert sum(block.redraws.values()) == 0
    assert block.ladder == {level: {} for level in BUILD_LADDER}


def test_a_redraw_of_a_task_outside_the_batch_is_refused() -> None:
    log = _log()
    log.add(_redraw(_task(ONE_VERSION, 9), Outcome.FAILED))

    with pytest.raises(ValueError, match="not in the batch"):
        challenge_report(BATCH, log)


def test_an_empty_batch_prints_its_heading_alone() -> None:
    report = challenge_report([], RegenerationLog[TaskParameters]())

    assert render(report) == "Challenge report: 0 tasks in 0 cells\n"


def test_each_levels_total_matches_the_regeneration_logs_records(
    tmp_path: Path,
) -> None:
    # A cell whose batch at seed 0 reaches every ladder level, the backbone
    # included, in under a second.
    benchmark = load_benchmark(write_config(tmp_path))
    first = benchmark.config.grid.cells()[0]
    cell = Cell(
        first.num_sessions,
        replace(
            first.spec,
            versions=4,
            mode=Mode.DATED,
            lures=2,
            status=Status.CONFLICTING,
            hops=0,
        ),
    )
    tasks, regeneration_log = build_batch(
        benchmark, BatchParameters(0, (cell,), 2)
    )

    report = challenge_report(
        [
            (task.parameters, [draw.construction for draw in task.draws])
            for task in tasks
        ],
        regeneration_log,
    )

    logged = {
        level: sum(
            record.retry.level == level for record in regeneration_log.records
        )
        for level in BUILD_LADDER
    }
    reported = {
        level: sum(reasons.values())
        for level, reasons in report.cells[cell].ladder.items()
    }
    assert reported == logged
    # The backbone's total is read from the log itself, so the other three
    # levels are the check, and none of them may pass as a pair of zeros.
    assert all(reported.values()), reported
