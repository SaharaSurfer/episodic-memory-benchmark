import random
from collections.abc import Iterator

from mbench.challenge._merge import Slot, SlotPoint
from mbench.challenge._partial_log import PartialMergedLog, Placed, Refused
from mbench.challenge._recipes import TOP_UP, Transition
from mbench.challenge._recorder import Recorder
from mbench.challenge._targets import Candidate
from mbench.core.folds.registry import true_value
from mbench.core.records.commands import MutateCommand
from mbench.core.records.log import IntentStep, Log
from mbench.core.records.seeds import fork_seed, fork_stream
from mbench.core.step_groups import boundaries
from mbench.core.values.factory import Factory, FillRefusal
from mbench.core.values.protocol import ValueClass
from mbench.packs.spec import (
    LoadedMutateStep,
    LoadedOneOf,
    LoadedPack,
    MutateAction,
)


def place_top_ups(
    base: Log,
    pack: LoadedPack,
    target: Candidate,
    count: int,
    task_seed: int,
    recorder: Recorder,
) -> Placed | None:
    """That many more versions on the target's pair; None if one won't go."""

    (step,) = TOP_UP.steps
    # The one transition built so far: a MUTATE on the asked pair.
    assert step.transition is Transition.EXTEND

    # `Fresh`: no earlier version on the pair, the injected ones included.
    earlier = {node.value for node in target.holder.chain}
    partial = PartialMergedLog(base, pack, task_seed)

    # In placement order, each in a slot of its own; no step is undone, so
    # one that finds no point fails the target.
    for index in range(count):
        slot = Slot(step.slot, index)
        value = _place_top_up(
            partial, base, pack, target, frozenset(earlier), slot, task_seed
        )
        if value is None:
            return None
        earlier.add(value)

    return partial.placed()


def _place_top_up(
    partial: PartialMergedLog,
    base: Log,
    pack: LoadedPack,
    target: Candidate,
    earlier: frozenset[ValueClass],
    slot: Slot,
    task_seed: int,
) -> ValueClass | None:
    """One more version kept on the partial log: its value; None if none."""

    holder = target.holder
    streams = _Streams(task_seed, slot, pack)
    avoid = {holder.relation: earlier}
    last = partial.after_last_write(target)

    for point in _points(base, pack, last, streams.sampler):
        # A top-up is a dry run of one step, so each point opens its own.
        run = partial.dry_run()
        entry = run.registry_at(point).entry(holder.entity)
        if entry is None:
            continue
        current = true_value(entry, holder.relation)
        if current is None:
            continue

        # A fill holds only where it was drawn, so each point draws anew.
        value = streams.factory.next_value(entry, holder.relation, avoid)
        if isinstance(value, FillRefusal):
            continue
        action = pack.action_for(holder.type, holder.relation, (current, value))
        if action is None:
            continue
        mirrored = _mirrored(pack, action, run.instance, streams.mirror)
        if mirrored is None:
            continue
        intent_step, initiator, source = mirrored

        command = MutateCommand(
            point.session,
            initiator,
            action.name,
            referent=holder.entity,
            # A status action writes the status it fixes, naming none.
            value=None if action.fixes is not None else value,
            source=source,
        )
        # A retry is told to the recorder; none is yet, so a refused point
        # is passed over unlogged.
        if isinstance(run.step(point, slot, command, intent_step), Refused):
            continue

        partial.keep(run)
        return value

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
    base: Log, pack: LoadedPack, last: SlotPoint, stream: random.Random
) -> Iterator[SlotPoint]:
    """The slot points from the last write's on, in a seeded order."""

    # From the last write's own session on, though the core refuses a
    # second write there and the filter counts only later sessions: kept as
    # it is so seeded placements don't move.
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
