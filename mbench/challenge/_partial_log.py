import copy
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum, auto

from mbench.challenge._dates import datable
from mbench.challenge._merge import (
    Injection,
    Merged,
    Slot,
    SlotKind,
    SlotPoint,
    merge,
    merged_after,
    merged_before,
)
from mbench.challenge._refusals import PlacementRefusal
from mbench.challenge._targets import Candidate, written_pairs
from mbench.core.folds.registry import Registry, fold_world
from mbench.core.legality.predicate import Refusal, decide
from mbench.core.legality.replay import IllegalPosition, replay
from mbench.core.records.commands import Command
from mbench.core.records.ids import IdAllocator, NodeId
from mbench.core.records.log import (
    AcceptedCommand,
    Disclosure,
    InitEvent,
    IntentStep,
    Log,
)
from mbench.core.records.seeds import fork_seed
from mbench.packs.spec import DecoyEntry, LoadedPack


class ConflictStep(StrEnum):
    """The step of its binding ladder a decoy conflict was placed at."""

    # A far entity of the asked type, on the asked relation.
    ASKED_RELATION = auto()
    # Any far pair that isn't a once relation.
    ANY_FAR_PAIR = auto()
    # No conflict: an agreeing double disclosure in its slot.
    AGREEING = auto()


@dataclass(frozen=True)
class Decoy:
    """A decoy drawn for a slot the cell left: its entry, and its fate."""

    entry: DecoyEntry
    kind: SlotKind
    # False if no far binding took it, which left its slot empty.
    placed: bool
    # For a conflict's decoy form, the ladder step it was placed at; None
    # for any other entry, or one left empty.
    step: ConflictStep | None = None


@dataclass(frozen=True)
class Placed:
    """The injections a target took, and the merged log they make."""

    injections: tuple[Injection, ...]
    merged: Merged
    # Per kind, the slots left empty: decoys no far binding took, and
    # slots no entry of the decoy mix fit.
    empty: Mapping[SlotKind, int] = field(default_factory=dict)
    # Every decoy drawn, in the order drawn.
    decoys: tuple[Decoy, ...] = ()


@dataclass(frozen=True)
class Refused:
    """Why a step was refused: the check's reason, and the core's detail."""

    reason: PlacementRefusal
    # None for the dates, whose test says only that no dating is left.
    detail: Refusal | IllegalPosition | None = None


# The predicate's refusals with a reason of their own; any other is counted
# as the predicate's.
_PREDICATE_REASONS = {
    Refusal.ANCHOR_SAME_ZONE: PlacementRefusal.ANCHOR_SAME_ZONE,
    Refusal.IDENTIFIER_TAKEN: PlacementRefusal.IDENTIFIER_TAKEN,
}


def refused_by_predicate(refusal: Refusal) -> Refused:
    """The predicate's refusal under its own reason, else the predicate's."""

    return Refused(
        _PREDICATE_REASONS.get(refusal, PlacementRefusal.PREDICATE), refusal
    )


class PartialMergedLog:
    """The base log with the dry runs kept so far, and their ids."""

    def __init__(
        self,
        base: Log,
        pack: LoadedPack,
        task_seed: int,
        slots: Mapping[SlotKind, int],
    ) -> None:
        """Start from the base with nothing kept, and every slot free."""

        self._base = base
        self._pack = pack
        # Per kind, the slots the budget holds.
        self._slots = dict(slots)
        self._kept: tuple[Injection, ...] = ()
        self._empty: Counter[SlotKind] = Counter()
        self._runs_kept = 0
        self._highest_instance = _highest_instance(base)
        self._allocator = IdAllocator(
            fork_seed(task_seed, "ids"), used=_allocated_ids(base)
        )

    def after_last_write(self, target: Candidate) -> SlotPoint:
        """The slot point just after the last command writing the pair."""

        holder = target.holder
        pair = (holder.entity, holder.relation)
        last = holder.last_write

        # A new injection at an injection's point goes after it, so that
        # point is the one just after its write.
        for injection in self._kept:
            if pair in written_pairs(injection.accepted):
                last = max(last, injection.point)

        return last

    def dry_run(self) -> "DryRun":
        """A recipe instance at slot points, on its own copy of the ids."""

        return DryRun(
            self, self._next_instance(), (), copy.copy(self._allocator)
        )

    def keep(self, run: "DryRun") -> None:
        """Add the run's injections, in their order, and the ids it drew."""

        # A run opened before another was kept holds a stale number and ids.
        if run._partial is not self or run.instance != self._next_instance():
            raise ValueError("this dry run was opened on another state")

        # A run with nothing in it uses no instance number.
        if not run._injections:
            return

        self._kept += run._injections
        self._runs_kept += 1
        self._allocator = run._allocator

    def trial(self) -> "PartialMergedLog":
        """A copy to place several recipes on, adopted back only whole."""

        # Nothing it holds is changed in place: keeping a run replaces it.
        return copy.copy(self)

    def adopt(
        self, trial: "PartialMergedLog", decoy: DecoyEntry | None = None
    ) -> None:
        """Take what the trial kept as kept here, marked as the decoy's."""

        # A trial of another log, or of this one before it kept more, would
        # lose what was kept since.
        kept = len(self._kept)
        if (
            trial._base is not self._base
            or len(trial._kept) < kept
            or any(
                mine is not theirs
                for mine, theirs in zip(self._kept, trial._kept, strict=False)
            )
        ):
            raise ValueError("this trial was opened on another state")

        self._kept = trial._kept[:kept] + tuple(
            replace(injection, decoy=decoy) for injection in trial._kept[kept:]
        )
        self._runs_kept = trial._runs_kept
        self._allocator = trial._allocator

    def leave_empty(self, kind: SlotKind) -> None:
        """Leave the kind's next slot empty: no decoy took it."""

        self._empty = self._empty + Counter({kind: 1})

    def next_slot(self, kind: SlotKind) -> Slot:
        """The kind's next slot no kept injection fills nor is left empty."""

        return self._next_slot((), kind)

    def slots_left(self, kind: SlotKind) -> int:
        """How many slots of the kind no kept injection fills."""

        return self._slots_left((), kind)

    def placed(self) -> Placed:
        """The kept injections in placement order, and their merged log."""

        return Placed(
            self._kept, merge(self._base, self._kept), Counter(self._empty)
        )

    def _next_instance(self) -> int:
        """The number the next kept run takes: above the base's and the kept."""

        return self._highest_instance + self._runs_kept + 1

    def _next_slot(self, run: tuple[Injection, ...], kind: SlotKind) -> Slot:
        """The kind's next slot past the kept, the run's and the empty."""

        return Slot(kind, self._taken(run)[kind])

    def _slots_left(self, run: tuple[Injection, ...], kind: SlotKind) -> int:
        """The kind's slots none of the kept, run or empty take; < 0 if over."""

        return self._slots.get(kind, 0) - self._taken(run)[kind]

    def _taken(self, run: tuple[Injection, ...]) -> Counter[SlotKind]:
        """Per kind, the slots the kept and the run fill, or left empty."""

        used = Counter(injection.slot.kind for injection in self._kept + run)

        return used + self._empty

    def _registry_at(
        self, run: tuple[Injection, ...], point: SlotPoint
    ) -> Registry:
        """The registry at the point, with the kept and the run's in place."""

        before = merged_before(self._base, self._kept + run, point)

        return fold_world(
            (record for accepted in before for record in accepted.records),
            self._pack,
        )

    def _after(
        self, run: tuple[Injection, ...], point: SlotPoint
    ) -> tuple[AcceptedCommand, ...]:
        """The merged commands after the point, kept and the run's in place."""

        return merged_after(self._base, self._kept + run, point)

    def _decide(
        self, command: Command, registry: Registry, allocator: IdAllocator
    ) -> AcceptedCommand | Refusal:
        """The core's predicate on the registry, drawing from the allocator."""

        return decide(command, registry, self._pack, allocator)

    def _check_merged(self, run: tuple[Injection, ...]) -> Refused | None:
        """The merged log with the run in it, checked downstream and dated."""

        injections = self._kept + run
        log = merge(self._base, injections).log

        # The predicate at the point passed; this re-checks every command
        # after it, base and injected, and what each one stored.
        illegal = replay(log, self._pack)
        if illegal is not None:
            return Refused(PlacementRefusal.DOWNSTREAM_REPLAY, illegal)

        if not datable(log, injections, self._pack):
            return Refused(PlacementRefusal.DATE_INFEASIBLE)

        return None


class DryRun:
    """One recipe instance, each step checked at its own slot point."""

    def __init__(
        self,
        partial: PartialMergedLog,
        instance: int,
        injections: tuple[Injection, ...],
        allocator: IdAllocator,
    ) -> None:
        """Open on the partial merged log as it is, numbered as given."""

        self._partial = partial
        self.instance = instance
        # The steps accepted so far, in recipe order.
        self._injections = injections
        self._allocator = allocator

    def fork(self) -> "DryRun":
        """A run going on from this one, with the same instance number."""

        return DryRun(
            self._partial,
            self.instance,
            self._injections,
            copy.copy(self._allocator),
        )

    @property
    def injections(self) -> tuple[Injection, ...]:
        """The steps accepted so far, in recipe order."""

        return self._injections

    def merged(self) -> Merged:
        """The base with the kept runs and this one's steps merged in."""

        partial = self._partial

        return merge(partial._base, partial._kept + self._injections)

    def next_slot(self, kind: SlotKind) -> Slot:
        """The kind's next slot, past the budget if the kept and run fill it."""

        # A step is placed before its slots are checked, so a drawn
        # alternative is never steered toward the one that fits.
        return self._partial._next_slot(self._injections, kind)

    def fits_slots(self) -> bool:
        """Whether the kept and the run fill no more slots than the budget."""

        return all(
            self._partial._slots_left(self._injections, kind) >= 0
            for kind in SlotKind
        )

    def registry_at(self, point: SlotPoint) -> Registry:
        """The registry at the point, kept runs and earlier steps in place."""

        self._check_point(point)

        return self._partial._registry_at(self._injections, point)

    def after(self, point: SlotPoint) -> tuple[AcceptedCommand, ...]:
        """The merged commands a step at the point would come before."""

        self._check_point(point)

        return self._partial._after(self._injections, point)

    def step(
        self,
        point: SlotPoint,
        slot: Slot,
        command: Command,
        intent_step: IntentStep | None,
        second_mirrored: IntentStep | None = None,
        counted_from: int | None = None,
    ) -> Injection | Refused:
        """The command checked at the point, downstream, and for its dates."""

        registry = self.registry_at(point)

        # A copy, so a refused step leaves the run as it was.
        allocator = copy.copy(self._allocator)
        outcome = self._partial._decide(command, registry, allocator)
        if isinstance(outcome, Refusal):
            return refused_by_predicate(outcome)

        injection = Injection(
            point,
            slot,
            replace(outcome, intent_step=intent_step),
            second_mirrored,
            counted_from=counted_from,
        )
        refused = self._partial._check_merged(self._injections + (injection,))
        if refused is not None:
            return refused

        self._injections += (injection,)
        self._allocator = allocator

        return injection

    def _check_point(self, point: SlotPoint) -> None:
        """Raise if the point is before the run's previous step."""

        # Equal points are allowed: the merge keeps them in recipe order.
        if self._injections and point < self._injections[-1].point:
            raise ValueError(
                f"{point} is before the previous step's, "
                f"{self._injections[-1].point}"
            )


def _highest_instance(base: Log) -> int:
    """The highest intent instance the base numbered, 0 if none."""

    return max(
        (
            accepted.intent_step.instance
            for accepted in base.accepted
            if accepted.intent_step is not None
        ),
        default=0,
    )


def _allocated_ids(base: Log) -> frozenset[NodeId]:
    """Every node id the base log allocated."""

    ids: set[NodeId] = set()

    for record in base.records:
        if isinstance(record, InitEvent):
            ids.add(record.new_id)
        elif isinstance(record, Disclosure):
            ids.add(record.node_id)

    return frozenset(ids)
