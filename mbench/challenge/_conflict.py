import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from mbench.challenge._avoid import held_later
from mbench.challenge._extensions import shuffled_points
from mbench.challenge._merge import Slot, SlotPoint
from mbench.challenge._mirrored import (
    Mirrored,
    allowed_sessions,
    drawn_steps,
    mirror,
    written_in,
)
from mbench.challenge._partial_log import (
    DryRun,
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
from mbench.core.step_groups import boundaries
from mbench.core.values.factory import ConflictDraft, FillRefusal
from mbench.core.values.protocol import ValueClass
from mbench.packs.spec import (
    LoadedMutateStep,
    LoadedPack,
    MutateAction,
    SourceKind,
    counts_from,
    owners_speakers,
)


@dataclass(frozen=True)
class _Contesting:
    """One conflict being placed: what each point it tries reads."""

    partial: PartialMergedLog
    # Per session of the base, the sequence numbers a new record may follow.
    groups: Mapping[int, tuple[int, ...]]
    pack: LoadedPack
    holder: HeldPair
    earlier: frozenset[ValueClass]
    slot: Slot
    streams: Streams
    sources: list[tuple[str, str]]
    mirrorable: Callable[[LoadedMutateStep], bool]
    # The session of each write on the pair's entity before the conflict.
    writes: tuple[int, ...]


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
    probe = partial.dry_run()
    # A later statement would resolve the conflict, so it follows every
    # write of the pair, injected ones included, and every READ of it; and
    # where it seals the entity, every base act on the entity. A pair takes
    # one write a session, and only a live entity is written.
    touched = max(partial.after_last_write(target), holder.last_touch)
    sessions = tuple(s for s in holder.live_sessions if s > touched.session)
    contesting = _Contesting(
        partial,
        boundaries(base, pack),
        pack,
        holder,
        earlier,
        slot,
        Streams(task_seed, slot, pack),
        _equally_weighty(pack),
        _contestable_step(pack, holder),
        written_in(probe.merged().log, holder.entity),
    )
    refused: list[PlacementRefusal] = []

    # A pack with no two sources of equal authority states no conflict. A
    # status's two values are two moves, each mirrored once the values are
    # drawn, and those depend on the point: so the point comes first.
    if not contesting.sources:
        contested = None
    elif holder.relation == pack.entity_types[holder.type].status:
        contested = _placed(contesting, sessions, None, recorder, refused)
    else:
        contested = _value_placed(
            contesting, probe, sessions, recorder, refused
        )

    if contested is not None:
        retried(recorder, Level.SESSION, refused, placed=True)
        return contested

    # Bound to its pair, like a top-up, so with no point left it fails.
    if not refused:
        recorder.placement_refused(PlacementRefusal.NO_LEGAL_SESSION)
    retried(recorder, Level.SESSION, refused, placed=False)

    return None


def _value_placed(
    contesting: _Contesting,
    probe: DryRun,
    sessions: Sequence[int],
    recorder: Recorder,
    refused: list[PlacementRefusal],
) -> tuple[ValueClass, ValueClass] | None:
    """A value relation's conflict, its step drawn before its point."""

    pack, holder = contesting.pack, contesting.holder
    if not sessions:
        return None

    # Every session offered follows the pair's last write, so the pair holds
    # one value at each. An action fixing nothing takes any value its gate
    # lets it start from, so one MUTATE writes both values from there.
    entry = probe.registry_at(SlotPoint(min(sessions), -1)).entry(holder.entity)
    current = None if entry is None else true_value(entry, holder.relation)
    writer = (
        None
        if current is None
        else pack.action_for(holder.type, holder.relation, (current, current))
    )
    if writer is None:
        return None

    # The step first, then only the sessions its window allows. A step
    # allowing none, or refused at each point it allows, is dropped and
    # drawn again among the rest.
    for mirrored in drawn_steps(
        pack,
        lambda step: contesting.mirrorable(step)
        and step.action_type == writer.name,
        probe.instance,
        contesting.streams.mirror,
        # A contest is the core's own shape, which no intent writes.
        shaped=False,
    ):
        allowed = allowed_sessions(
            pack, mirrored[0], sessions, contesting.writes
        )
        if not allowed:
            recorder.placement_refused(PlacementRefusal.NO_LEGAL_SESSION)
            refused.append(PlacementRefusal.NO_LEGAL_SESSION)
            continue

        contested = _placed(contesting, allowed, mirrored, recorder, refused)
        if contested is not None:
            return contested

    return None


def _placed(
    contesting: _Contesting,
    sessions: Sequence[int],
    mirrored: Mirrored | None,
    recorder: Recorder,
    refused: list[PlacementRefusal],
) -> tuple[ValueClass, ValueClass] | None:
    """The conflict kept at the first point that takes it: its two values."""

    # `mirrored` is a value relation's step, drawn before the point; None
    # for a status, whose steps are drawn at each point.
    pack, holder, streams = (
        contesting.pack,
        contesting.holder,
        contesting.streams,
    )

    for point in shuffled_points(contesting.groups, sessions, streams.sampler):
        run = contesting.partial.dry_run()
        registry = run.registry_at(point)
        entry = registry.entry(holder.entity)
        if entry is None:
            continue
        current = true_value(entry, holder.relation)
        if current is None:
            continue
        counted_from = counts_from(contesting.writes, point.session)

        # A status's moves are mirrored once their values are drawn, by
        # steps sharing the initiator of the one drawn here, each among
        # those whose window allows the point.
        drawn = mirrored or mirror(
            pack,
            contesting.mirrorable,
            run.instance,
            counted_from,
            point.session,
            streams.mirror,
            shaped=False,
        )
        if drawn is None:
            continue
        intent_step, step = drawn

        later = held_later(
            run.after(point), registry, pack, holder.type, holder.relation
        )
        draft = ConflictDraft(
            point.session,
            step.initiator,
            holder.entity,
            holder.relation,
            # Drawn in order, so either source may state either value.
            streams.sources.choice(contesting.sources),
        )
        command = streams.factory.fill(
            draft, registry, {holder.relation: contesting.earlier | later}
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
        if mirrored is None:
            moves = _moves_mirrored(
                pack,
                contesting.mirrorable,
                names,
                step.initiator,
                run.instance,
                counted_from,
                point.session,
                streams.mirror,
            )
            if moves is None:
                continue
            intent_step, second = moves
        # The step mirrored must use the MUTATE that writes both values.
        elif any(name != step.action_type for name in names):
            continue

        outcome = run.step(
            point,
            contesting.slot,
            command,
            intent_step,
            second,
            counted_from=counted_from,
        )
        if isinstance(outcome, Refused):
            recorder.placement_refused(outcome.reason)
            refused.append(outcome.reason)
            continue

        contesting.partial.keep(run)
        return command.a, command.b

    return None


def _moves_mirrored(
    pack: LoadedPack,
    mirrorable: Callable[[LoadedMutateStep], bool],
    moves: list[str],
    initiator: str,
    instance: int,
    counted_from: int,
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
            pack,
            framing(move),
            instance,
            counted_from,
            session,
            stream,
            shaped=False,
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
