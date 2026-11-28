import copy
from dataclasses import dataclass, replace
from enum import StrEnum, auto

from mbench.challenge._merge import (
    Injection,
    Merged,
    Slot,
    SlotPoint,
    merge,
    merged_before,
)
from mbench.challenge._targets import Candidate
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
    MutateEvent,
)
from mbench.core.records.seeds import fork_seed
from mbench.packs.spec import LoadedPack


@dataclass(frozen=True)
class Placed:
    """The injections a target took, and the merged log they make."""

    injections: tuple[Injection, ...]
    merged: Merged


class Check(StrEnum):
    """A check a step of a dry run can be refused by, in the order run."""

    # The core's predicate, on the registry at the step's slot point.
    PREDICATE = auto()
    # The core's replay of the whole merged log, the step in place.
    DOWNSTREAM_REPLAY = auto()


@dataclass(frozen=True)
class Refused:
    """Why a step was refused: the check, and the core's own detail."""

    check: Check
    detail: Refusal | IllegalPosition


class PartialMergedLog:
    """The base log with the dry runs kept so far, and their ids."""

    def __init__(self, base: Log, pack: LoadedPack, task_seed: int) -> None:
        """Start from the base with nothing kept."""

        self._base = base
        self._pack = pack
        self._kept: tuple[Injection, ...] = ()
        self._runs_kept = 0
        self._highest_instance = _highest_instance(base)
        self._allocator = IdAllocator(
            fork_seed(task_seed, "ids"), used=_allocated_ids(base)
        )

    def after_last_write(self, target: Candidate) -> SlotPoint:
        """The slot point just after the last command writing the pair."""

        last = _last_base_write(self._base, target)

        # A new injection at an injection's point goes after it, so that
        # point is the one just after its write.
        for injection in self._kept:
            if _writes(injection.accepted, target):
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

    def placed(self) -> Placed:
        """The kept injections in placement order, and their merged log."""

        return Placed(self._kept, merge(self._base, self._kept))

    def _next_instance(self) -> int:
        """The number the next kept run takes: above the base's and the kept."""

        return self._highest_instance + self._runs_kept + 1

    def _registry_at(
        self, run: tuple[Injection, ...], point: SlotPoint
    ) -> Registry:
        """The registry at the point, with the kept and the run's in place."""

        before = merged_before(self._base, self._kept + run, point)

        return fold_world(
            (record for accepted in before for record in accepted.records),
            self._pack,
        )

    def _decide(
        self, command: Command, registry: Registry, allocator: IdAllocator
    ) -> AcceptedCommand | Refusal:
        """The core's predicate on the registry, drawing from the allocator."""

        return decide(command, registry, self._pack, allocator)

    def _replay(self, run: tuple[Injection, ...]) -> IllegalPosition | None:
        """The first illegal position of the merged log with the run in it."""

        return replay(merge(self._base, self._kept + run).log, self._pack)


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

    def registry_at(self, point: SlotPoint) -> Registry:
        """The registry at the point, kept runs and earlier steps in place."""

        self._check_point(point)

        return self._partial._registry_at(self._injections, point)

    def step(
        self,
        point: SlotPoint,
        slot: Slot,
        command: Command,
        intent_step: IntentStep | None,
    ) -> Injection | Refused:
        """The command checked at the point, in place and downstream."""

        registry = self.registry_at(point)

        # A copy, so a refused step leaves the run as it was.
        allocator = copy.copy(self._allocator)
        outcome = self._partial._decide(command, registry, allocator)
        if isinstance(outcome, Refusal):
            return Refused(Check.PREDICATE, outcome)

        injection = Injection(
            point, slot, replace(outcome, intent_step=intent_step)
        )
        # The predicate at the point passed; this re-checks every command
        # after it, base and injected, and what each one stored.
        illegal = self._partial._replay(self._injections + (injection,))
        if illegal is not None:
            return Refused(Check.DOWNSTREAM_REPLAY, illegal)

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


def _last_base_write(base: Log, target: Candidate) -> SlotPoint:
    """The point just after the base command last writing the pair."""

    last: SlotPoint | None = None
    # Per session, the base records counted so far.
    counted: dict[int, int] = {}

    for accepted in base.accepted:
        if not accepted.records:
            continue
        session = accepted.records[0].session
        counted[session] = counted.get(session, 0) + len(accepted.records)
        if _writes(accepted, target):
            last = SlotPoint(session, counted[session] - 1)

    # A candidate's pair holds a value, so some base command wrote it.
    assert last is not None, f"nothing in the base writes {target}"
    return last


def _writes(accepted: AcceptedCommand, target: Candidate) -> bool:
    """Whether the command's event writes the target's pair."""

    for record in accepted.records:
        match record:
            case InitEvent(new_id=entity) | MutateEvent(referent=entity):
                if entity == target.entity and target.relation in record.writes:
                    return True

    return False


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
