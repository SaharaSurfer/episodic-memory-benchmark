import copy
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace

from mbench.challenge._anchors import Anchors, anchors
from mbench.challenge._dates import datable, date_problem
from mbench.challenge._days import DateProblem, WrittenDay, days_on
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
from mbench.challenge._placed import Placed
from mbench.challenge._refusals import PlacementRefusal
from mbench.challenge._streams import Streams
from mbench.challenge._targets import chain_values, last_writes
from mbench.core.dates import DateConstraint
from mbench.core.folds.graph import Graph, Pair, fold_trace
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
    written_pairs,
)
from mbench.core.records.seeds import fork_seed
from mbench.core.step_groups import boundaries
from mbench.core.values.protocol import ValueClass
from mbench.packs.spec import DecoyEntry, LoadedPack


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


class _KeptCache:
    """What the kept state answers, each read once: replaced on a keep."""

    def __init__(self) -> None:
        """Open with nothing read."""

        # Every answer is immutable, so only a keep or an adopt, which
        # change what is kept, can make one stale.
        self.merged: Merged | None = None
        self.graph: Graph | None = None
        self.anchors: Mapping[str, Anchors] | None = None
        # Per slot point, as a run with no steps yet sees it.
        self.registries: dict[SlotPoint, Registry] = {}
        self.after: dict[SlotPoint, tuple[AcceptedCommand, ...]] = {}


class PartialMergedLog:
    """The base log with the dry runs kept so far, and what they hold."""

    def __init__(
        self,
        base: Log,
        pack: LoadedPack,
        attempt_seed: int,
        slots: Mapping[SlotKind, int],
    ) -> None:
        """Start from the base with nothing kept, and every slot free."""

        self._base = base
        self._pack = pack
        # Every stream a placement on it draws from is forked from this.
        self._attempt_seed = attempt_seed
        # Per session of the base, the sequence numbers a new record may
        # follow; per pair the base writes, the point after its last write.
        self._boundaries = boundaries(base, pack)
        self._last_writes = last_writes(base)
        # Per kind, the slots the budget holds.
        self._slots = dict(slots)
        self._kept: tuple[Injection, ...] = ()
        # The sides drawn to keep a lure's day off the held pair's, which
        # every later dating meets.
        self._apart: tuple[DateConstraint, ...] = ()
        self._empty: Counter[SlotKind] = Counter()
        self._runs_kept = 0
        self._highest_instance = _highest_instance(base)
        self._allocator = IdAllocator(
            fork_seed(attempt_seed, "ids"), used=_allocated_ids(base)
        )
        self._cache = _KeptCache()

    @property
    def base(self) -> Log:
        """The base log the injections are merged into."""

        return self._base

    @property
    def pack(self) -> LoadedPack:
        """The pack the base was written with."""

        return self._pack

    @property
    def attempt_seed(self) -> int:
        """The seed of the attempt the log is placed for."""

        return self._attempt_seed

    @property
    def boundaries(self) -> Mapping[int, tuple[int, ...]]:
        """Per session of the base, the sequence numbers a record may follow."""

        return self._boundaries

    def streams(self, slot: Slot, build: int = 0) -> Streams:
        """The streams the slot draws from in this attempt, per build of it."""

        return Streams(self._attempt_seed, slot, self._pack, build)

    def merged(self) -> Merged:
        """The base with the kept injections merged in."""

        if self._cache.merged is None:
            self._cache.merged = merge(self._base, self._kept)

        return self._cache.merged

    def graph(self) -> Graph:
        """The kept merged log, folded."""

        if self._cache.graph is None:
            self._cache.graph = fold_trace(
                self.merged().log.records, self._pack
            )

        return self._cache.graph

    def anchors(self) -> Mapping[str, Anchors]:
        """Per nameable type, each kept entity's anchor, by creation."""

        if self._cache.anchors is None:
            self._cache.anchors = anchors(
                self.merged().log, self.graph(), self._pack
            )

        return self._cache.anchors

    def values_on(self, pair: Pair) -> frozenset[ValueClass]:
        """Every value the pair holds as kept, either side of a conflict."""

        return chain_values(self.graph().update_chain(pair))

    def date_problem(self) -> DateProblem:
        """The kept merged log's sessions and every bound on their dates."""

        return date_problem(
            self.merged().log, self._kept, self._pack, self._apart
        )

    def keep_apart(self, pair: Pair, held: tuple[WrittenDay, ...]) -> bool:
        """Keep each day on the pair off every held one; False if one can't."""

        sides = self._sides(self.graph(), (), (), pair, held)
        if sides is None:
            return False
        self._apart += sides

        return True

    def last_write(self, pair: Pair) -> SlotPoint:
        """The slot point just after the last command writing the pair."""

        # A new injection at an injection's point goes after it, so that
        # point is the one just after its write.
        written = [
            injection.point
            for injection in self._kept
            if pair in written_pairs(injection.accepted)
        ]
        base = self._last_writes.get(pair)
        if base is not None:
            written.append(base)
        # Asked only of a pair the base or a kept injection writes.
        assert written, pair

        return max(written)

    def dry_run(self) -> "DryRun":
        """A recipe instance at slot points, on its own copy of the ids."""

        return DryRun(
            self, self._next_instance(), (), copy.copy(self._allocator), ()
        )

    def keep(self, run: "DryRun") -> None:
        """Add the run's injections, in their order, and the ids it drew."""

        # A run opened before another was kept holds a stale number and ids.
        if run._partial is not self or run.instance != self._next_instance():
            raise ValueError("this dry run was opened on another state")

        # A run with nothing in it uses no instance number, and draws no
        # side, which only follows a step.
        if not run._injections:
            return

        self._kept += run._injections
        self._apart += run._apart
        self._runs_kept += 1
        self._allocator = run._allocator
        self._cache = _KeptCache()

    def trial(self) -> "PartialMergedLog":
        """A copy to place several recipes on, adopted back only whole."""

        # Nothing it holds is changed in place: keeping a run replaces it.
        # Its cache is its own, so what it reads once it keeps more is
        # never read here.
        trial = copy.copy(self)
        trial._cache = _KeptCache()

        return trial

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
            or trial._apart[: len(self._apart)] != self._apart
        ):
            raise ValueError("this trial was opened on another state")

        self._kept = trial._kept[:kept] + tuple(
            replace(injection, decoy=decoy) for injection in trial._kept[kept:]
        )
        self._apart = trial._apart
        self._runs_kept = trial._runs_kept
        self._allocator = trial._allocator
        self._cache = _KeptCache()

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
            self._kept, self.merged(), Counter(self._empty), apart=self._apart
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

        # Between two keeps, every point of every placement is asked again.
        cached = self._cache.registries.get(point) if not run else None
        if cached is not None:
            return cached

        before = merged_before(self._base, self._kept + run, point)
        registry = fold_world(
            (record for accepted in before for record in accepted.records),
            self._pack,
        )
        if not run:
            self._cache.registries[point] = registry

        return registry

    def _after(
        self, run: tuple[Injection, ...], point: SlotPoint
    ) -> tuple[AcceptedCommand, ...]:
        """The merged commands after the point, kept and the run's in place."""

        cached = self._cache.after.get(point) if not run else None
        if cached is not None:
            return cached

        after = merged_after(self._base, self._kept + run, point)
        if not run:
            self._cache.after[point] = after

        return after

    def _decide(
        self, command: Command, registry: Registry, allocator: IdAllocator
    ) -> AcceptedCommand | Refusal:
        """The core's predicate on the registry, drawing from the allocator."""

        return decide(command, registry, self._pack, allocator)

    def _sides(
        self,
        graph: Graph,
        run: tuple[Injection, ...],
        apart: tuple[DateConstraint, ...],
        pair: Pair,
        held: tuple[WrittenDay, ...],
    ) -> tuple[DateConstraint, ...] | None:
        """The sides keeping the pair's days off the held; None if pinned."""

        # `graph` is the merged log with the run in it, `apart` the sides
        # the run drew, after the kept ones.
        days = days_on(graph, pair)
        assert days is not None, pair
        injections = self._kept + run
        problem = date_problem(
            merge(self._base, injections).log,
            injections,
            self._pack,
            self._apart + apart,
        )

        return problem.sides(days, held, self._attempt_seed)

    def _check_merged(
        self, run: tuple[Injection, ...], apart: tuple[DateConstraint, ...]
    ) -> Refused | None:
        """The merged log with the run in it, checked downstream and dated."""

        # `apart` holds the sides the run drew, after the kept ones.
        injections = self._kept + run
        log = merge(self._base, injections).log

        # The predicate at the point passed; this re-checks every command
        # after it, base and injected, and what each one stored.
        illegal = replay(log, self._pack)
        if illegal is not None:
            return Refused(PlacementRefusal.DOWNSTREAM_REPLAY, illegal)

        if not datable(log, injections, self._pack, self._apart + apart):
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
        apart: tuple[DateConstraint, ...],
    ) -> None:
        """Open on the partial merged log as it is, numbered as given."""

        self._partial = partial
        self.instance = instance
        # The steps accepted so far, in recipe order.
        self._injections = injections
        self._allocator = allocator
        # The sides drawn so far to keep a lure's day off the held pair's.
        self._apart = apart

    def fork(self) -> "DryRun":
        """A run going on from this one, with the same instance number."""

        return DryRun(
            self._partial,
            self.instance,
            self._injections,
            copy.copy(self._allocator),
            self._apart,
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
        refused = self._partial._check_merged(
            self._injections + (injection,), self._apart
        )
        if refused is not None:
            return refused

        self._injections += (injection,)
        self._allocator = allocator

        return injection

    def keep_apart(
        self, pair: Pair, held: tuple[WrittenDay, ...]
    ) -> Refused | None:
        """Keep each day on the pair off every held one, or refuse the run."""

        partial = self._partial
        graph = fold_trace(self.merged().log.records, partial.pack)
        sides = partial._sides(graph, self._injections, self._apart, pair, held)
        # A day pinned to a held one leaves no side a dating can meet.
        if sides is None:
            return Refused(PlacementRefusal.DATE_INFEASIBLE)
        self._apart += sides

        return None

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
