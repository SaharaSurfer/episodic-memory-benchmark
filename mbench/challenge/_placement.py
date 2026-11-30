import random
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

from mbench.challenge._avoid import held_later
from mbench.challenge._lures import place_lure
from mbench.challenge._merge import Slot, SlotKind, SlotPoint
from mbench.challenge._mirrored import made_in, mirror, using
from mbench.challenge._partial_log import (
    PartialMergedLog,
    Placed,
    Refused,
    refused_by_predicate,
)
from mbench.challenge._recipes import (
    CONFLICT,
    LURE_UPDATE,
    TOP_UP,
    Transition,
)
from mbench.challenge._recorder import Recorder
from mbench.challenge._refusals import LureUpdateFailure, PlacementRefusal
from mbench.challenge._targets import (
    Candidate,
    HeldPair,
    base_touches,
    written_pairs,
)
from mbench.challenge._tries import Streams, retried
from mbench.challenge.spec import ChallengeSpec, Status
from mbench.config import ChallengeNumbers
from mbench.core.folds.graph import fold_trace
from mbench.core.folds.registry import true_value
from mbench.core.legality.predicate import Refusal
from mbench.core.records.commands import (
    ConflictingDoubleDisclosureCommand,
    MutateCommand,
)
from mbench.core.records.ids import NodeId
from mbench.core.records.log import IntentStep, Log
from mbench.core.records.seeds import fork_seed, fork_stream
from mbench.core.regeneration_log import Level
from mbench.core.step_groups import boundaries
from mbench.core.values.factory import ConflictDraft, FillRefusal
from mbench.core.values.protocol import ValueClass
from mbench.packs.spec import (
    LoadedMutateStep,
    LoadedPack,
    MutateAction,
    SourceKind,
    owners_speakers,
)


@dataclass(frozen=True)
class _Extended:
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


def place_injections(
    base: Log,
    pack: LoadedPack,
    target: Candidate,
    spec: ChallengeSpec,
    numbers: ChallengeNumbers,
    task_seed: int,
    restart: int,
    recorder: Recorder,
) -> Placed | None:
    """The cell's injections on the target, in order; None if one won't go."""

    # A first attempt draws as one never restarted; each restart draws
    # anew, every stream of it, or it would make what failed again.
    attempt_seed = (
        task_seed if restart == 0 else fork_seed(task_seed, "restart", restart)
    )

    partial = PartialMergedLog(
        base,
        pack,
        attempt_seed,
        {
            SlotKind.UPDATE: numbers.update_slots,
            SlotKind.INIT: numbers.init_slots,
            SlotKind.DOUBLE_DISCLOSURE: numbers.double_disclosure_slots,
        },
    )
    # Every value the held pair holds, the injected ones included, which an
    # injected lure's value is kept off.
    held = {node.value for node in target.holder.chain}
    # `Fresh`: no earlier version on the pair; and no value a lure's end
    # pair holds, so each lure stays one.
    earlier = held | target.lure_values

    # The filter kept only a pair short of the cell with the slots and the
    # sessions its top-ups need.
    missing = spec.versions - len(target.holder.chain)
    (top_up,) = TOP_UP.steps
    # The one transition a top-up makes: a MUTATE on the asked pair.
    assert top_up.transition is Transition.EXTEND

    # Least flexible first: the top-ups, each in a slot of its own, then the
    # conflict after them. No step is undone, so one that finds no point
    # fails the target.
    for index in range(missing):
        value = _place_extension(
            partial,
            base,
            pack,
            _top_up_pair(partial, base, target),
            frozenset(earlier),
            Slot(top_up.slot, index),
            attempt_seed,
            recorder,
        )
        if value is None:
            return None
        earlier.add(value)
        held.add(value)

    if spec.status is Status.CONFLICTING:
        (contest,) = CONFLICT.steps
        assert contest.transition is Transition.CONTEST
        contested = _place_conflict(
            partial,
            base,
            pack,
            target,
            frozenset(earlier),
            Slot(contest.slot, 0),
            attempt_seed,
            recorder,
        )
        if contested is None:
            return None
        held.update(contested)

    # Then the lures the backbone didn't make, each an INIT in a slot of its
    # own, with its forced tail in slots of theirs, and the update drawn for
    # it. The config holds every grid cell's INITs, so a cell beyond them is
    # no grid's.
    lures = range(spec.lures - len(target.lures))
    if len(lures) > numbers.init_slots:
        return None
    for ordinal in lures:
        if not _place_lure_and_update(
            partial,
            base,
            pack,
            target,
            frozenset(held),
            # A relation no MUTATE writes gives no lure a chain, nor the
            # named entity, so there is no update to draw.
            target.holder.writable
            # Read off the task seed, never the attempt's, so that how often
            # a cell fails says nothing of lure chains.
            and lure_updated(task_seed, ordinal, numbers),
            numbers,
            attempt_seed,
            recorder,
        ):
            return None

    return partial.placed()


def lure_updated(
    task_seed: int, ordinal: int, numbers: ChallengeNumbers
) -> bool:
    """Whether the injected lure at the ordinal gets an update."""

    # Read off the task seed and the config alone, never the cell, so a
    # lure's chain says nothing about the cell. A lure rebuilt keeps it.
    stream = fork_stream(task_seed, "lure_update", ordinal)

    return stream.random() < numbers.lure_update_probability


def _place_lure_and_update(
    partial: PartialMergedLog,
    base: Log,
    pack: LoadedPack,
    target: Candidate,
    held: frozenset[ValueClass],
    updated: bool,
    numbers: ChallengeNumbers,
    task_seed: int,
    recorder: Recorder,
) -> bool:
    """One more lure kept, with its update if drawn; False if none goes."""

    failed: list[LureUpdateFailure] = []

    # The lure and its update are placed together, on a trial kept only
    # whole: an update with no point is no reason to keep its lure.
    for build in range(1 + numbers.lure_rebuilds):
        trial = partial.trial()
        end = place_lure(
            trial,
            base,
            pack,
            target,
            held,
            numbers,
            task_seed,
            recorder,
            build,
        )
        # A lure out of near edits fails its target, rebuilt or not.
        if end is None:
            break

        failure = (
            _place_lure_update(
                trial, base, pack, target, held, end, task_seed, recorder
            )
            if updated
            else None
        )
        if failure is not None:
            failed.append(failure)
            continue

        partial.adopt(trial)
        retried(recorder, Level.BINDING, failed, placed=True)
        return True

    retried(recorder, Level.BINDING, failed, placed=False)

    return False


def _place_lure_update(
    trial: PartialMergedLog,
    base: Log,
    pack: LoadedPack,
    target: Candidate,
    held: frozenset[ValueClass],
    end: NodeId,
    task_seed: int,
    recorder: Recorder,
) -> LureUpdateFailure | None:
    """The update of the lure's end pair kept on the trial; why not, if not."""

    (update,) = LURE_UPDATE.steps
    # The one transition an update makes: a MUTATE on the lure's end pair.
    assert update.transition is Transition.EXTEND

    # The lure's tail may take update slots, leaving none for it.
    if trial.slots_left(update.slot) < 1:
        return LureUpdateFailure.NO_UPDATE_SLOT

    value = _place_extension(
        trial,
        base,
        pack,
        _lure_pair(trial, base, target, end),
        # `Fresh` and `Off`: no earlier version on the lure's pair, and none
        # the held pair holds, so the lure stays one.
        held | _values(trial, pack, target, end),
        trial.next_slot(update.slot),
        task_seed,
        recorder,
    )
    if value is None:
        return LureUpdateFailure.UPDATE_UNPLACED

    return None


def _lure_pair(
    trial: PartialMergedLog, base: Log, target: Candidate, end: NodeId
) -> _Extended:
    """The lure's end pair, as an update after its last write moves it on."""

    placed = trial.placed()
    pair = (end, target.holder.relation)
    # A fresh end's INIT writes the pair, so some injection does; a far
    # holder's, the backbone did, which may READ it too.
    base_write, reads = base_touches(base, pair)
    last = max(
        (
            *(() if base_write is None else (base_write,)),
            *(
                injection.point
                for injection in placed.injections
                if pair in written_pairs(injection.accepted)
            ),
        )
    )
    # Sessions are numbered from 1, so the highest is the scenario's length.
    sessions = max(base.sessions, default=0)

    # Legality refuses a session its end is no longer live in. The end is of
    # the held type.
    return _Extended(
        end,
        target.holder.type,
        target.holder.relation,
        tuple(range(last.session + 1, sessions + 1)),
        reads,
        made_in(placed.merged.log, end),
    )


def _values(
    trial: PartialMergedLog, pack: LoadedPack, target: Candidate, end: NodeId
) -> frozenset[ValueClass]:
    """Every value the lure's end pair holds on the trial so far."""

    log = trial.placed().merged.log
    graph = fold_trace(log.records, pack)

    return frozenset(
        node.value for node in graph.update_chain((end, target.holder.relation))
    )


def _top_up_pair(
    partial: PartialMergedLog, base: Log, target: Candidate
) -> _Extended:
    """The asked pair, as a top-up after its last write moves it on."""

    holder = target.holder
    last = partial.after_last_write(target)

    # A pair takes one write a session, and only a live entity is written.
    return _Extended(
        holder.entity,
        holder.type,
        holder.relation,
        tuple(s for s in holder.live_sessions if s > last.session),
        holder.reads,
        made_in(base, holder.entity),
    )


def _place_extension(
    partial: PartialMergedLog,
    base: Log,
    pack: LoadedPack,
    pair: _Extended,
    avoided: frozenset[ValueClass],
    slot: Slot,
    task_seed: int,
    recorder: Recorder,
) -> ValueClass | None:
    """One more version of the pair kept off the avoided: its value, or None."""

    streams = Streams(task_seed, slot, pack)
    refused: list[PlacementRefusal] = []

    for point in _shuffled_points(base, pack, pair.sessions, streams.sampler):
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
        # A point no step using the action may land at is not offered.
        mirrored = mirror(
            pack,
            using(action.name),
            run.instance,
            pair.made,
            point.session,
            streams.mirror,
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

        command = MutateCommand(
            point.session,
            step.initiator,
            action.name,
            referent=pair.entity,
            # A status action writes the status it fixes, naming none.
            value=None if action.fixes is not None else value,
            source=step.source,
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


def _place_conflict(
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

    # None if it finds no point.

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

    # Bound to the target's pair, like a top-up, so with no point left the
    # candidate fails.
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
        drawn = mirror(pack, framing(move), instance, made, session, stream)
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

    return _shuffled_points(base, pack, sessions, stream)


def _shuffled_points(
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
