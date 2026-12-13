from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

from mbench.challenge.construction import (
    ConflictStep,
    ConstructionReport,
    FilterReason,
    PlacementRefusal,
    RecipeName,
    SlotKind,
)
from mbench.challenge.cue import CueForm
from mbench.challenge.draw import EvidencePosition
from mbench.challenge.spec import Mode, Status
from mbench.config import Cell
from mbench.core.records.frozen import freeze_fields
from mbench.core.regeneration_log import (
    Level,
    Outcome,
    RegenerationLog,
    RegenerationRecord,
    Stage,
)
from mbench.task import TaskParameters

# One task of a batch: its parameters and the construction report of each
# backbone it was tried on, in draw order.
type TaskReports = tuple[TaskParameters, Sequence[ConstructionReport]]

# A relation as a stratum names it: its entity type's, then its own name.
type Relation = tuple[str, str]

# The levels the build pass retries at, in ladder order: rendering's turn
# and task levels come after the build, so this report never lists them.
_BUILD_LADDER = (Level.SESSION, Level.BINDING, Level.TARGET, Level.BACKBONE)


@dataclass(frozen=True)
class Share:
    """A cell's A's share of disclosures over its built tasks."""

    mean: float
    low: float
    high: float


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
    # Per build ladder level, every one listed, the retries at it by reason in
    # the order each reason first came; the backbone's from the redraws.
    ladder: Mapping[Level, Mapping[Enum, int]]
    # Every refused placement of an injected step, by reason, including a
    # placement no session could take, which no session retry records.
    placement_refusals: Mapping[PlacementRefusal, int]
    # How many targets tried, over every draw, were placed anew that often.
    restarts: Mapping[int, int]
    # The measures below are summed over the built tasks alone, the last
    # draw of each that built one. Every kind is listed, as is every form
    # and position.
    empty_slots: Mapping[SlotKind, int]
    # None when no task was built, or none built had a disclosure.
    share: Share | None
    # None under latest mode, which draws no cue.
    cue_forms: Mapping[CueForm, int] | None
    positions: Mapping[EvidencePosition, int]
    # In the order first drawn.
    relations: Mapping[Relation, int]
    # Per counted lure, the recipe that injected it; None for a backbone one.
    lure_recipes: Mapping[RecipeName | None, int]
    # The fallback step every placed decoy conflict ended at.
    conflict_steps: Mapping[ConflictStep, int]

    @property
    def built(self) -> int:
        """How many of the cell's tasks a challenge was built for."""

        return self.tasks - self.unfilled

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
) -> dict[Cell, list[RegenerationRecord[TaskParameters]]]:
    """Per cell, the task builder's backbone redraws, in the log's order."""

    redraws: dict[Cell, list[RegenerationRecord[TaskParameters]]] = {
        cell: [] for cell in cells
    }

    for record in regeneration_log.records:
        retry = record.retry
        if (retry.stage, retry.level) != (Stage.TASK_BUILDER, Level.BACKBONE):
            continue

        # A redraw of a task the batch doesn't hold would be counted where
        # its construction reports aren't.
        if record.task not in held:
            raise ValueError(
                f"a redraw of a task not in the batch: {record.task}"
            )
        redraws[record.task.cell].append(record)

    return redraws


def _block(
    cell: Cell,
    tasks: list[Sequence[ConstructionReport]],
    redraws: Sequence[RegenerationRecord[TaskParameters]],
) -> CellBlock:
    """One cell's block, from its tasks' reports and its redraws."""

    draws = [report for reports in tasks for report in reports]
    # A task's last draw is the one a challenge was built on, if any was.
    built = [
        reports[-1] for reports in tasks if reports[-1].stratum is not None
    ]
    refusals: Counter[FilterReason] = Counter()
    placement_refusals: Counter[PlacementRefusal] = Counter()
    for report in draws:
        refusals.update(report.refusals)
        placement_refusals.update(report.placement_refusals)
    outcomes = Counter(record.retry.outcome for record in redraws)

    return CellBlock(
        tasks=len(tasks),
        unfilled=len(tasks) - len(built),
        backbone_draws=len(draws),
        redraws={outcome: outcomes[outcome] for outcome in Outcome},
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
        ladder=_ladder(draws, redraws),
        placement_refusals={
            reason: placement_refusals[reason]
            for reason in PlacementRefusal
            if placement_refusals[reason]
        },
        restarts=dict(
            sorted(
                Counter(
                    restarts for report in draws for restarts in report.restarts
                ).items()
            )
        ),
        empty_slots={
            kind: sum(report.empty_slots.get(kind, 0) for report in built)
            for kind in SlotKind
        },
        share=_share(built),
        cue_forms=(
            None
            if cell.spec.mode is Mode.LATEST
            else _per_member(CueForm, (report.cue_form for report in built))
        ),
        positions=_per_member(
            EvidencePosition,
            (report.stratum.position for report in built if report.stratum),
        ),
        relations=Counter(
            (report.stratum.type, report.stratum.relation)
            for report in built
            if report.stratum
        ),
        lure_recipes=_lure_recipes(built),
        conflict_steps=_per_member(
            ConflictStep,
            (decoy.step for report in built for decoy in report.decoys),
        ),
    )


def _ladder(
    draws: Sequence[ConstructionReport],
    redraws: Sequence[RegenerationRecord[TaskParameters]],
) -> dict[Level, Mapping[Enum, int]]:
    """Per build ladder level, every one listed, its retries by reason."""

    ladder: dict[Level, Counter[Enum]] = {
        level: Counter() for level in _BUILD_LADDER
    }

    # Challenge construction's retries never reach the backbone level, which
    # only the task builder's redraws do.
    retries = [retry for report in draws for retry in report.retries]
    retries.extend(record.retry for record in redraws)
    for retry in retries:
        ladder[retry.level][retry.reason] += 1

    return dict(ladder)


def _per_member[E: Enum](
    members: type[E], drawn: Iterable[E | None]
) -> dict[E, int]:
    """Per member of the enumeration, how often it was drawn, 0 included."""

    counts = Counter(member for member in drawn if member is not None)

    return {member: counts[member] for member in members}


def _share(built: Sequence[ConstructionReport]) -> Share | None:
    """The mean and range of the built tasks' A's share of disclosures."""

    shares = [
        share
        for report in built
        if (share := report.injected_share) is not None
    ]
    if not shares:
        return None

    return Share(sum(shares) / len(shares), min(shares), max(shares))


def _lure_recipes(
    built: Sequence[ConstructionReport],
) -> dict[RecipeName | None, int]:
    """Per counted lure, the recipe that injected it, the backbone's first."""

    counts = Counter(
        lookalike.recipe
        for report in built
        for lookalike in report.lookalikes
        if lookalike.lure
    )
    order: list[RecipeName | None] = [None, *RecipeName]

    return {recipe: counts[recipe] for recipe in order if counts[recipe]}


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


NOTHING_BUILT = "n/a, nothing built"


def _block_lines(block: CellBlock) -> list[str]:
    """A cell's measures, one line each."""

    redrawn = sum(block.redraws.values())
    redraw_text = f"redrawn {redrawn}"
    if redrawn:
        redraw_text += (
            f" ({block.redraws[Outcome.SUCCEEDED]} succeeded,"
            f" {block.redraws[Outcome.FAILED]} failed)"
        )

    return [
        f"tasks: {block.tasks}, unfilled {block.unfilled}",
        f"backbone draws: {block.backbone_draws}, {redraw_text}",
        f"candidates: {block.candidates}",
        f"refused: {_counts(block.refusals) or '(none)'}",
        "no injection needed: "
        + (
            "n/a, by construction"
            if block.no_injection is None
            else str(block.no_injection)
        ),
        *(
            f"ladder, {level}: {_total_and_reasons(reasons)}"
            for level, reasons in block.ladder.items()
        ),
        f"placement refused: {_counts(block.placement_refusals) or '(none)'}",
        "restarts per target tried: "
        + (
            ", ".join(
                f"{restarts} x{targets}"
                for restarts, targets in block.restarts.items()
            )
            or "(none tried)"
        ),
        *_built_lines(block),
    ]


BUILT_LABELS = (
    "empty decoy slots",
    "A's share of disclosures",
    "cue forms",
    "evidence positions",
    "relations",
    "lure recipes",
    "decoy conflict steps",
)


def _built_lines(block: CellBlock) -> list[str]:
    """The measures taken over the built tasks alone, one line each."""

    # One rule for them all, so a cell with nothing built reads the same on
    # every line and nothing is divided by its zero built tasks.
    if not block.built:
        return [f"{label}: {NOTHING_BUILT}" for label in BUILT_LABELS]

    # The draw balances each marginal in expectation. A relation's target
    # would need the relations each backbone could have given, which no
    # report names, so relations print without one. The thirds' target is
    # uniform over all three, though a relation may hold candidates in
    # fewer.
    position_target = block.built / len(block.positions)
    texts = (
        _counts(block.empty_slots),
        _share_text(block.share),
        "n/a, latest mode"
        if block.cue_forms is None
        else _counts(block.cue_forms),
        f"{_counts(block.positions)};"
        f" uniform target {position_target:.2f} each",
        ", ".join(
            f"{entity_type}.{relation} {count}"
            for (entity_type, relation), count in block.relations.items()
        ),
        _lure_recipes_text(block.lure_recipes),
        _counts(block.conflict_steps),
    )

    return [
        f"{label}: {text}"
        for label, text in zip(BUILT_LABELS, texts, strict=True)
    ]


def _counts[K: Enum](counts: Mapping[K, int]) -> str:
    """Each key with its count, in the mapping's order."""

    return ", ".join(f"{key} {count}" for key, count in counts.items())


def _total_and_reasons[K: Enum](reasons: Mapping[K, int]) -> str:
    """A level's total, followed by its count per reason if it has any."""

    total = sum(reasons.values())
    if not total:
        return "0"

    return f"{total} ({_counts(reasons)})"


def _share_text(share: Share | None) -> str:
    """A's share as its mean and range."""

    if share is None:
        return "n/a, no disclosure built"

    return f"mean {share.mean:.3f}, range {share.low:.3f} to {share.high:.3f}"


def _lure_recipes_text(recipes: Mapping[RecipeName | None, int]) -> str:
    """Each lure recipe with its count, the backbone's as such."""

    if not recipes:
        return "(none)"

    return ", ".join(
        f"{'backbone' if recipe is None else recipe} {count}"
        for recipe, count in recipes.items()
    )
