from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from mbench.challenge.construction import ConstructionReport, FilterReason
from mbench.challenge.spec import Status
from mbench.config import Cell
from mbench.core.records.frozen import freeze_fields
from mbench.core.regeneration_log import (
    Level,
    Outcome,
    RegenerationLog,
    Stage,
)
from mbench.task import TaskParameters

# One task of a batch: its parameters and the construction report of each
# backbone it was tried on, in draw order.
type TaskReports = tuple[TaskParameters, Sequence[ConstructionReport]]


@dataclass(frozen=True)
class CellBlock:
    """What a batch measured for one cell: its feasibility and its cost."""

    tasks: int
    # The tasks no backbone up to the cap could take.
    unfilled: int
    # Every backbone the cell's tasks were tried on, first draws included.
    backbone_draws: int
    # The draws after a task's first, by whether a challenge was built on it.
    redraws: Mapping[Outcome, int]
    # Summed over every backbone drawn, as are the two counts below.
    candidates: int
    refusals: Mapping[FilterReason, int]
    # None for a conflicting cell: the backbone never writes a conflict, so
    # its every candidate needs one injected.
    no_injection: int | None

    def __post_init__(self) -> None:
        """Hold the counts by key read-only."""

        freeze_fields(self)


@dataclass(frozen=True)
class ChallengeReport:
    """The measures of a batch of tasks, one block per cell."""

    # In the order each cell's first task appears in the batch.
    cells: Mapping[Cell, CellBlock]

    def __post_init__(self) -> None:
        """Hold the blocks read-only."""

        freeze_fields(self)


def challenge_report(
    batch: Iterable[TaskReports],
    regeneration_log: RegenerationLog[TaskParameters],
) -> ChallengeReport:
    """The report of a batch, from its construction reports and redraws."""

    by_cell: dict[Cell, list[Sequence[ConstructionReport]]] = {}
    held: set[TaskParameters] = set()
    for parameters, reports in batch:
        by_cell.setdefault(parameters.cell, []).append(reports)
        held.add(parameters)

    redraws = _redraws(regeneration_log, by_cell.keys(), held)

    return ChallengeReport(
        {
            cell: _block(cell, tasks, redraws[cell])
            for cell, tasks in by_cell.items()
        }
    )


def _redraws(
    regeneration_log: RegenerationLog[TaskParameters],
    cells: Iterable[Cell],
    held: set[TaskParameters],
) -> dict[Cell, Counter[Outcome]]:
    """Per cell, the task builder's backbone redraws by outcome."""

    redraws: dict[Cell, Counter[Outcome]] = {cell: Counter() for cell in cells}

    for record in regeneration_log.records:
        if (record.stage, record.level) != (Stage.TASK_BUILDER, Level.BACKBONE):
            continue

        # A redraw of a task the batch doesn't hold would be counted where
        # its construction reports aren't.
        if record.task not in held:
            raise ValueError(
                f"a redraw of a task not in the batch: {record.task}"
            )
        redraws[record.task.cell][record.outcome] += 1

    return redraws


def _block(
    cell: Cell,
    tasks: list[Sequence[ConstructionReport]],
    redraws: Counter[Outcome],
) -> CellBlock:
    """One cell's block, from its tasks' reports and its redraws."""

    draws = [report for reports in tasks for report in reports]
    refusals: Counter[FilterReason] = Counter()
    for report in draws:
        refusals.update(report.refusals)

    return CellBlock(
        tasks=len(tasks),
        # A task's last draw is the one a challenge was built on, if any was.
        unfilled=sum(reports[-1].stratum is None for reports in tasks),
        backbone_draws=len(draws),
        redraws={outcome: redraws[outcome] for outcome in Outcome},
        candidates=sum(report.candidates for report in draws),
        # In the filter's row order, so the report reads the same each run.
        refusals={
            reason: refusals[reason]
            for reason in FilterReason
            if refusals[reason]
        },
        no_injection=(
            None
            if cell.spec.status is Status.CONFLICTING
            else sum(report.no_injection for report in draws)
        ),
    )


def render(report: ChallengeReport) -> str:
    """The report as the command prints it."""

    tasks = sum(block.tasks for block in report.cells.values())
    lines = [f"Challenge report: {tasks} tasks in {len(report.cells)} cells"]

    for cell, block in report.cells.items():
        lines.append("")
        lines.append(_cell_text(cell))
        lines.extend(f"  {line}" for line in _block_lines(block))

    return "\n".join(lines) + "\n"


def _cell_text(cell: Cell) -> str:
    """The line naming a cell by its six axes' levels."""

    spec = cell.spec

    return (
        f"num_sessions {cell.num_sessions}, versions {spec.versions},"
        f" {spec.mode}, lures {spec.lures}, {spec.status}, hops {spec.hops}"
    )


def _block_lines(block: CellBlock) -> list[str]:
    """A cell's measures, one line each."""

    redrawn = sum(block.redraws.values())
    redraw_text = f"redrawn {redrawn}"
    if redrawn:
        redraw_text += (
            f" ({block.redraws[Outcome.SUCCEEDED]} succeeded,"
            f" {block.redraws[Outcome.FAILED]} failed)"
        )

    refusals = ", ".join(
        f"{reason} {count}" for reason, count in block.refusals.items()
    )

    return [
        f"tasks: {block.tasks}, unfilled {block.unfilled}",
        f"backbone draws: {block.backbone_draws}, {redraw_text}",
        f"candidates: {block.candidates}",
        f"refused: {refusals or '(none)'}",
        "no injection needed: "
        + (
            "n/a, by construction"
            if block.no_injection is None
            else str(block.no_injection)
        ),
    ]
