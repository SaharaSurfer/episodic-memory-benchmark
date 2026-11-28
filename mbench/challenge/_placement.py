import copy
import random
from collections.abc import Iterator
from dataclasses import dataclass, replace

from mbench.challenge._merge import (
    Injection,
    Merged,
    Slot,
    SlotPoint,
    merge,
    merged_before,
)
from mbench.challenge._recipes import TOP_UP, Transition
from mbench.challenge._targets import Candidate
from mbench.core.folds.registry import fold_world, true_value
from mbench.core.legality.predicate import Refusal, decide
from mbench.core.legality.replay import replay
from mbench.core.records.commands import MutateCommand
from mbench.core.records.ids import IdAllocator, NodeId
from mbench.core.records.log import (
    AcceptedCommand,
    Disclosure,
    InitEvent,
    IntentStep,
    Log,
    MutateEvent,
)
from mbench.core.records.seeds import fork_seed, fork_stream
from mbench.core.step_groups import boundaries
from mbench.core.values.factory import Factory, FillRefusal
from mbench.packs.spec import (
    LoadedMutateStep,
    LoadedOneOf,
    LoadedPack,
    MutateAction,
)


@dataclass(frozen=True)
class Placed:
    """The injections a target took, and the merged log they make."""

    injections: tuple[Injection, ...]
    merged: Merged


def place_top_up(
    base: Log, pack: LoadedPack, target: Candidate, task_seed: int
) -> Placed | None:
    """One more version on the target's pair, placed legally; None if none."""

    (step,) = TOP_UP.steps
    # The one transition built so far: a MUTATE on the asked pair.
    assert step.transition is Transition.EXTEND

    if not _written_by_some_mutate(pack, target):
        return None

    slot = Slot(step.slot, 0)
    streams = _Streams(task_seed, slot, pack)
    # `Fresh`: no earlier version on the pair.
    avoid = {target.relation: frozenset(node.value for node in target.chain)}
    allocator = IdAllocator(fork_seed(task_seed, "ids"), used=_ids(base))
    instance = _highest_instance(base) + 1

    for point in _points(base, pack, target, streams.sampler):
        registry = fold_world(
            (
                record
                for accepted in merged_before(base, (), point)
                for record in accepted.records
            ),
            pack,
        )
        entry = registry.entry(target.entity)
        if entry is None:
            continue
        current = true_value(entry, target.relation)
        if current is None:
            continue

        # A fill holds only where it was drawn, so each point draws anew.
        value = streams.factory.next_value(entry, target.relation, avoid)
        if isinstance(value, FillRefusal):
            continue
        action = pack.action_for(target.type, target.relation, (current, value))
        if action is None:
            continue
        mirrored = _mirrored(pack, action, instance, streams.mirror)
        if mirrored is None:
            continue
        intent_step, initiator, source = mirrored

        command = MutateCommand(
            point.session,
            initiator,
            action.name,
            referent=target.entity,
            # A status action writes the status it fixes, naming none.
            value=None if action.fixes is not None else value,
            source=source,
        )
        tried = copy.copy(allocator)
        outcome = decide(command, registry, pack, tried)
        if isinstance(outcome, Refusal):
            continue

        injection = Injection(
            point, slot, replace(outcome, intent_step=intent_step)
        )
        merged = merge(base, (injection,))

        # The predicate at the point passed; this re-checks every command
        # after it, base and injected, and what each one stored.
        if replay(merged.log, pack) is None:
            return Placed((injection,), merged)

    return None


class _Streams:
    """The seeded streams one slot draws from, each of its own."""

    def __init__(self, task_seed: int, slot: Slot, pack: LoadedPack) -> None:
        """Fork the slot's streams from the task seed."""

        labels = (slot.kind.value, slot.index)
        self.sampler = fork_stream(task_seed, "sampler", *labels)
        self.mirror = fork_stream(task_seed, "mirror", *labels)
        self.factory = Factory(fork_seed(task_seed, "factory", *labels), pack)


def _points(
    base: Log, pack: LoadedPack, target: Candidate, stream: random.Random
) -> Iterator[SlotPoint]:
    """The slot points after the pair's last write, in a seeded order."""

    last = _last_write(base, target)
    after_write = [
        session for session in base.sessions if session >= last.session
    ]
    stream.shuffle(after_write)
    groups = boundaries(base, pack)

    # Sessions in shuffled order; within one, its boundaries in shuffled
    # order, so the first legal one is drawn uniformly among the legal.
    for session in after_write:
        points = [
            SlotPoint(session, after)
            for after in groups[session]
            if SlotPoint(session, after) >= last
        ]
        stream.shuffle(points)
        yield from points


def _last_write(base: Log, target: Candidate) -> SlotPoint:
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


def _written_by_some_mutate(pack: LoadedPack, target: Candidate) -> bool:
    """Whether any MUTATE of the pack writes the target's pair."""

    return any(
        isinstance(action, MutateAction)
        and action.referent_type == target.type
        and action.relation == target.relation
        for action in pack.action_types.values()
    )


def _mirrored(
    pack: LoadedPack,
    action: MutateAction,
    instance: int,
    stream: random.Random,
) -> tuple[IntentStep, str, str | None] | None:
    """An intent step using the action, drawn: its step, initiator, source."""

    steps = [
        (IntentStep(intent.name, number, instance), step)
        for intent in pack.intents.values()
        for number, top in enumerate(intent.steps)
        # A `one_of` is one step, whatever alternative ran.
        for step in (
            [s for alt in top.alternatives for s in alt.steps]
            if isinstance(top, LoadedOneOf)
            else [top]
        )
        # A MUTATE has no links, so its ActionType is its whole shape.
        if isinstance(step, LoadedMutateStep)
        and step.action_type == action.name
    ]
    if not steps:
        return None

    intent_step, step = stream.choice(steps)

    return intent_step, step.initiator, step.source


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


def _ids(base: Log) -> frozenset[NodeId]:
    """Every node id the base log allocated."""

    ids: set[NodeId] = set()

    for record in base.records:
        if isinstance(record, InitEvent):
            ids.add(record.new_id)
        elif isinstance(record, Disclosure):
            ids.add(record.node_id)

    return frozenset(ids)
