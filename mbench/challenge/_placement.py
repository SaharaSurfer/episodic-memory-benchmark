import random
from collections.abc import Iterator

from mbench.challenge._avoid import held_later
from mbench.challenge._merge import Slot, SlotPoint
from mbench.challenge._mirrored import made_in, window_admits
from mbench.challenge._partial_log import PartialMergedLog, Placed, Refused
from mbench.challenge._recipes import TOP_UP, Transition
from mbench.challenge._recorder import Recorder
from mbench.challenge._refusals import PlacementRefusal
from mbench.challenge._targets import Candidate, HeldPair
from mbench.core.folds.registry import true_value
from mbench.core.records.commands import MutateCommand
from mbench.core.records.log import IntentStep, Log
from mbench.core.records.seeds import fork_seed, fork_stream
from mbench.core.regeneration_log import Level, Outcome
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
            partial,
            base,
            pack,
            target,
            frozenset(earlier),
            slot,
            task_seed,
            recorder,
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
    recorder: Recorder,
) -> ValueClass | None:
    """One more version kept on the partial log: its value; None if none."""

    holder = target.holder
    streams = _Streams(task_seed, slot, pack)
    last = partial.after_last_write(target)
    made = made_in(base, holder.entity)
    refused: list[PlacementRefusal] = []

    for point in _points(base, pack, holder, last, streams.sampler):
        # A top-up is a dry run of one step, so each point opens its own.
        run = partial.dry_run()
        registry = run.registry_at(point)
        entry = registry.entry(holder.entity)
        if entry is None:
            continue
        current = true_value(entry, holder.relation)
        if current is None:
            continue

        # An injection lands mid-history, so besides what `Fresh` rules out
        # it avoids every identifier held after it: the registry at the
        # point sees only those before.
        later = held_later(
            run.after(point), registry, pack, holder.type, holder.relation
        )
        avoid = {holder.relation: earlier | later}

        # A fill holds only where it was drawn, so each point draws anew.
        value = streams.factory.next_value(entry, holder.relation, avoid)
        if value is FillRefusal.EXCLUSION_LIST_EMPTY:
            recorder.placement_refused(PlacementRefusal.EXCLUSION_LIST_EMPTY)
            refused.append(PlacementRefusal.EXCLUSION_LIST_EMPTY)
            continue
        if isinstance(value, FillRefusal):
            continue
        action = pack.action_for(holder.type, holder.relation, (current, value))
        if action is None:
            continue
        # A point no step using the action may land at is not offered.
        mirrored = _mirror(
            pack, action, run.instance, made, point.session, streams.mirror
        )
        if mirrored is None:
            continue
        intent_step, initiator, source = mirrored

        # The READ window, read off the base after the step's own
        # constraints. A top-up follows the pair's last write, so no write
        # comes between it and a later READ of the pair, whose value it
        # would replace.
        if any(point < read for read in holder.reads):
            recorder.placement_refused(PlacementRefusal.READ_WINDOW)
            refused.append(PlacementRefusal.READ_WINDOW)
            continue

        command = MutateCommand(
            point.session,
            initiator,
            action.name,
            referent=holder.entity,
            # A status action writes the status it fixes, naming none.
            value=None if action.fixes is not None else value,
            source=source,
        )
        outcome = run.step(point, slot, command, intent_step)
        if isinstance(outcome, Refused):
            recorder.placement_refused(outcome.reason)
            refused.append(outcome.reason)
            continue

        partial.keep(run)
        _retried(recorder, refused, placed=True)
        return value

    # The step is bound to the target's pair, so with no point left the
    # candidate fails. Each try is either refused or kept, so a slot with no
    # refusal reached no check.
    if not refused:
        recorder.placement_refused(PlacementRefusal.NO_LEGAL_SESSION)
    _retried(recorder, refused, placed=False)

    return None


def _retried(
    recorder: Recorder, refused: list[PlacementRefusal], placed: bool
) -> None:
    """Each refused try as a retry in another session or position."""

    for index, reason in enumerate(refused):
        # A retry succeeds if the try after it is kept: only the last can.
        succeeded = placed and index == len(refused) - 1
        recorder.retried(
            Level.SESSION,
            reason,
            Outcome.SUCCEEDED if succeeded else Outcome.FAILED,
            # Another point moves the injection, which the challenge holds.
            changes_content=True,
        )


class _Streams:
    """The seeded streams one slot draws from, each of its own."""

    def __init__(self, task_seed: int, slot: Slot, pack: LoadedPack) -> None:
        """Fork the slot's streams from the task seed."""

        labels = (slot.kind.value, slot.index)
        self.sampler = fork_stream(task_seed, "sampler", *labels)
        self.mirror = fork_stream(task_seed, "mirror", *labels)
        self.factory = Factory(fork_seed(task_seed, "factory", *labels), pack)


def _points(
    base: Log,
    pack: LoadedPack,
    holder: HeldPair,
    last: SlotPoint,
    stream: random.Random,
) -> Iterator[SlotPoint]:
    """The slot points the sampler offers after the last write, shuffled."""

    # A pair takes one write a session, and only a live entity is written.
    sessions = [
        session for session in holder.live_sessions if session > last.session
    ]
    stream.shuffle(sessions)
    groups = boundaries(base, pack)

    # Sessions in shuffled order; within one, its boundaries in shuffled
    # order, so the first legal one is drawn uniformly among the legal.
    for session in sessions:
        points = [SlotPoint(session, after) for after in groups[session]]
        stream.shuffle(points)
        yield from points


def _mirror(
    pack: LoadedPack,
    action: MutateAction,
    instance: int,
    made: int,
    session: int,
    stream: random.Random,
) -> tuple[IntentStep, str, str | None] | None:
    """A step using the action that may land in the session, drawn."""

    steps = [
        (intent_step, step)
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
        and window_admits(
            pack,
            intent_step := IntentStep(intent.name, number, instance),
            made,
            session,
        )
    ]
    if not steps:
        return None

    intent_step, step = stream.choice(steps)

    return intent_step, step.initiator, step.source
