import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from mbench.challenge._avoid import held_later
from mbench.challenge._merge import Slot, SlotPoint
from mbench.challenge._mirrored import made_in, mirror, using
from mbench.challenge._partial_log import PartialMergedLog, Refused
from mbench.challenge._recorder import Recorder
from mbench.challenge._refusals import PlacementRefusal
from mbench.challenge._targets import Candidate
from mbench.challenge._tries import Streams, retried
from mbench.core.folds.registry import true_value
from mbench.core.records.commands import (
    AgreeingDoubleDisclosureCommand,
    MutateCommand,
)
from mbench.core.records.ids import NodeId
from mbench.core.records.log import Log
from mbench.core.regeneration_log import Level
from mbench.core.step_groups import boundaries
from mbench.core.values.factory import FillRefusal
from mbench.core.values.protocol import ValueClass
from mbench.packs.spec import LoadedPack


@dataclass(frozen=True)
class Extended:
    """A pair an injected MUTATE moves on, and where the sampler may put it."""

    entity: NodeId
    type: str
    relation: str
    # The sessions it may land in, each after the pair's last write's.
    sessions: tuple[int, ...]
    # The slot point just after each base READ disclosing the pair.
    reads: tuple[SlotPoint, ...]
    # The session of the INIT that made the entity.
    made: int


def top_up_pair(
    partial: PartialMergedLog, base: Log, target: Candidate
) -> Extended:
    """The asked pair, as a top-up after its last write moves it on."""

    holder = target.holder
    last = partial.after_last_write(target)

    # A pair takes one write a session, and only a live entity is written.
    return Extended(
        holder.entity,
        holder.type,
        holder.relation,
        tuple(s for s in holder.live_sessions if s > last.session),
        holder.reads,
        made_in(base, holder.entity),
    )


def place_extension(
    partial: PartialMergedLog,
    base: Log,
    pack: LoadedPack,
    pair: Extended,
    avoided: frozenset[ValueClass],
    slot: Slot,
    task_seed: int,
    recorder: Recorder,
    agreeing: Sequence[tuple[str, str]] | None = None,
) -> ValueClass | None:
    """One more version of the pair kept off the avoided: its value, or None."""

    # Given the ordered pairs of sources it may cite, the version is an
    # agreeing double disclosure: both sources of a pair drawn state it.
    streams = Streams(task_seed, slot, pack)
    refused: list[PlacementRefusal] = []

    for point in shuffled_points(base, pack, pair.sessions, streams.sampler):
        # A step is a dry run of its own, so each point opens its own.
        run = partial.dry_run()
        registry = run.registry_at(point)
        entry = registry.entry(pair.entity)
        if entry is None:
            continue
        current = true_value(entry, pair.relation)
        if current is None:
            continue

        # An injection lands mid-history, so besides what its recipe rules
        # out it avoids every identifier held after it: the registry at the
        # point sees only those before.
        later = held_later(
            run.after(point), registry, pack, pair.type, pair.relation
        )
        avoid = {pair.relation: avoided | later}

        # A fill holds only where it was drawn, so each point draws anew.
        value = streams.factory.next_value(entry, pair.relation, avoid)
        if value is FillRefusal.EXCLUSION_LIST_EMPTY:
            recorder.placement_refused(PlacementRefusal.EXCLUSION_LIST_EMPTY)
            refused.append(PlacementRefusal.EXCLUSION_LIST_EMPTY)
            continue
        if isinstance(value, FillRefusal):
            continue
        action = pack.action_for(pair.type, pair.relation, (current, value))
        if action is None:
            continue
        # A double disclosure names its value, which a status action fixes.
        if agreeing is not None and action.fixes is not None:
            continue
        # A point no step using the action may land at is not offered.
        mirrored = mirror(
            pack,
            using(action.name),
            run.instance,
            pair.made,
            point.session,
            streams.mirror,
            shaped=True,
        )
        if mirrored is None:
            continue
        intent_step, step = mirrored

        # The READ window, read off the base after the step's own
        # constraints. The step follows the pair's last write, so no write
        # comes between it and a later READ of the pair, whose value it
        # would replace.
        if any(point < read for read in pair.reads):
            recorder.placement_refused(PlacementRefusal.READ_WINDOW)
            refused.append(PlacementRefusal.READ_WINDOW)
            continue

        command: MutateCommand | AgreeingDoubleDisclosureCommand
        if agreeing is None:
            command = MutateCommand(
                point.session,
                step.initiator,
                action.name,
                referent=pair.entity,
                # A status action writes the status it fixes, naming none.
                value=None if action.fixes is not None else value,
                source=step.source,
            )
        else:
            command = AgreeingDoubleDisclosureCommand(
                point.session,
                step.initiator,
                action.name,
                pair.entity,
                value,
                streams.sources.choice(agreeing),
            )
        outcome = run.step(point, slot, command, intent_step)
        if isinstance(outcome, Refused):
            recorder.placement_refused(outcome.reason)
            refused.append(outcome.reason)
            continue

        partial.keep(run)
        retried(recorder, Level.SESSION, refused, placed=True)
        return value

    # The step is bound to its pair, so with no point left it fails. Each
    # try is either refused or kept, so a slot with no refusal reached no
    # check.
    if not refused:
        recorder.placement_refused(PlacementRefusal.NO_LEGAL_SESSION)
    retried(recorder, Level.SESSION, refused, placed=False)

    return None


def shuffled_points(
    base: Log,
    pack: LoadedPack,
    sessions: Sequence[int],
    stream: random.Random,
) -> Iterator[SlotPoint]:
    """Every boundary of the sessions, sessions and boundaries shuffled."""

    shuffled = list(sessions)
    stream.shuffle(shuffled)
    groups = boundaries(base, pack)

    # Sessions in shuffled order; within one, its boundaries in shuffled
    # order, so the first legal one is drawn uniformly among the legal.
    for session in shuffled:
        points = [SlotPoint(session, after) for after in groups[session]]
        stream.shuffle(points)
        yield from points
