import random
from collections.abc import Callable, Iterator

from mbench.challenge._avoid import held_later
from mbench.challenge._extensions import shuffled_points
from mbench.challenge._merge import Slot, SlotPoint
from mbench.challenge._mirrored import made_in, mirror
from mbench.challenge._partial_log import (
    PartialMergedLog,
    Refused,
    refused_by_predicate,
)
from mbench.challenge._recorder import Recorder
from mbench.challenge._refusals import PlacementRefusal
from mbench.challenge._targets import Candidate, HeldPair
from mbench.challenge._tries import Streams, retried
from mbench.core.folds.registry import true_value
from mbench.core.legality.predicate import Refusal
from mbench.core.records.commands import ConflictingDoubleDisclosureCommand
from mbench.core.records.log import IntentStep, Log
from mbench.core.regeneration_log import Level
from mbench.core.values.factory import ConflictDraft, FillRefusal
from mbench.core.values.protocol import ValueClass
from mbench.packs.spec import (
    LoadedMutateStep,
    LoadedPack,
    MutateAction,
    SourceKind,
    owners_speakers,
)


def place_conflict(
    partial: PartialMergedLog,
    base: Log,
    pack: LoadedPack,
    target: Candidate,
    earlier: frozenset[ValueClass],
    slot: Slot,
    task_seed: int,
    recorder: Recorder,
) -> tuple[ValueClass, ValueClass] | None:
    """The conflict kept after the pair's last touch, its two values."""

    # None if it finds no point. The target is the cell's, or a decoy's far
    # binding: a conflict's decoy form keeps every constraint of its own.

    holder = target.holder
    streams = Streams(task_seed, slot, pack)
    # A later statement would resolve the conflict, so it follows every
    # write of the pair, injected ones included, and every READ of it; and
    # where it seals the entity, every base act on the entity.
    touched = max(partial.after_last_write(target), holder.last_touch)
    made = made_in(base, holder.entity)
    sources = _equally_weighty(pack)
    mirrorable = _contestable_step(pack, holder)
    # A status's two values are two moves, each with a step of its own.
    contests_status = holder.relation == pack.entity_types[holder.type].status
    refused: list[PlacementRefusal] = []

    # A pack with no two sources of equal authority states no conflict.
    if not sources:
        recorder.placement_refused(PlacementRefusal.NO_LEGAL_SESSION)
        retried(recorder, Level.SESSION, refused, placed=False)
        return None

    for point in _points(base, pack, holder, touched, streams.sampler):
        run = partial.dry_run()
        registry = run.registry_at(point)
        entry = registry.entry(holder.entity)
        if entry is None:
            continue
        current = true_value(entry, holder.relation)
        if current is None:
            continue

        # A value relation's two values are written by one MUTATE, so one
        # step of it is mirrored, and its initiator is the event's. A
        # status's moves are mirrored once their values are drawn, by steps
        # sharing the initiator of the one drawn here.
        mirrored = mirror(
            pack,
            mirrorable,
            run.instance,
            made,
            point.session,
            streams.mirror,
            # A contest is the core's own shape, which no intent writes.
            shaped=False,
        )
        if mirrored is None:
            continue
        intent_step, step = mirrored

        later = held_later(
            run.after(point), registry, pack, holder.type, holder.relation
        )
        draft = ConflictDraft(
            point.session,
            step.initiator,
            holder.entity,
            holder.relation,
            # Drawn in order, so either source may state either value.
            streams.sources.choice(sources),
        )
        command = streams.factory.fill(
            draft, registry, {holder.relation: earlier | later}
        )
        if command is FillRefusal.EXCLUSION_LIST_EMPTY:
            recorder.placement_refused(PlacementRefusal.EXCLUSION_LIST_EMPTY)
            refused.append(PlacementRefusal.EXCLUSION_LIST_EMPTY)
            continue
        if isinstance(command, FillRefusal):
            continue
        if isinstance(command, Refusal):
            reason = refused_by_predicate(command).reason
            recorder.placement_refused(reason)
            refused.append(reason)
            continue
        assert isinstance(command, ConflictingDoubleDisclosureCommand)

        writers = [
            pack.action_for(holder.type, holder.relation, (current, value))
            for value in (command.a, command.b)
        ]
        if any(writer is None for writer in writers):
            continue
        names = [writer.name for writer in writers if writer is not None]

        second: IntentStep | None = None
        if contests_status:
            moves = _moves_mirrored(
                pack,
                mirrorable,
                names,
                step.initiator,
                run.instance,
                made,
                point.session,
                streams.mirror,
            )
            if moves is None:
                continue
            intent_step, second = moves
        # The step mirrored must use the MUTATE that writes both values.
        elif any(name != step.action_type for name in names):
            continue

        outcome = run.step(point, slot, command, intent_step, second)
        if isinstance(outcome, Refused):
            recorder.placement_refused(outcome.reason)
            refused.append(outcome.reason)
            continue

        partial.keep(run)
        retried(recorder, Level.SESSION, refused, placed=True)
        return command.a, command.b

    # Bound to its pair, like a top-up, so with no point left it fails.
    if not refused:
        recorder.placement_refused(PlacementRefusal.NO_LEGAL_SESSION)
    retried(recorder, Level.SESSION, refused, placed=False)

    return None


def _moves_mirrored(
    pack: LoadedPack,
    mirrorable: Callable[[LoadedMutateStep], bool],
    moves: list[str],
    initiator: str,
    instance: int,
    made: int,
    session: int,
    stream: random.Random,
) -> tuple[IntentStep, IntentStep] | None:
    """Per move of a status conflict, a step using it by the initiator."""

    def framing(move: str) -> Callable[[LoadedMutateStep], bool]:
        """The test of a step mirroring the move, by the initiator."""

        return lambda step: (
            mirrorable(step)
            and step.action_type == move
            and step.initiator == initiator
        )

    mirrored = []
    for move in moves:
        drawn = mirror(
            pack, framing(move), instance, made, session, stream, shaped=False
        )
        if drawn is None:
            return None
        mirrored.append(drawn[0])

    first, second = mirrored

    return first, second


def _equally_weighty(pack: LoadedPack) -> list[tuple[str, str]]:
    """Every ordered pair of sources a conflict may cite, in a fixed order."""

    # One document may state both values, as two messages; one speaker
    # giving two figures reads as a self-correction.
    return [
        (first.id, second.id)
        for first in pack.sources.values()
        for second in pack.sources.values()
        if first.authority == second.authority
        and not (first.id == second.id and first.kind is SourceKind.SPEAKER)
    ]


def _contestable_step(
    pack: LoadedPack, holder: HeldPair
) -> Callable[[LoadedMutateStep], bool]:
    """The test of a step a conflict on the pair may mirror."""

    # The owner can't be unsure of a change it stated itself.
    owners = owners_speakers(pack.speakers.values(), pack.owner)
    writers = {
        action.name
        for action in pack.action_types.values()
        if isinstance(action, MutateAction)
        and action.referent_type == holder.type
        and action.relation == holder.relation
    }

    def contestable(step: LoadedMutateStep) -> bool:
        """Whether the step is one a conflict on the pair may mirror."""

        source = step.source or pack.default_sources[step.initiator]

        return step.action_type in writers and source not in owners

    return contestable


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

    return shuffled_points(base, pack, sessions, stream)
