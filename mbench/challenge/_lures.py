import random
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from itertools import islice

from mbench.challenge._anchors import (
    AnchorValues,
    anchors,
    edited,
    in_near_zone,
    in_same_zone,
    near_edits,
)
from mbench.challenge._avoid import held_later, held_later_per_relation
from mbench.challenge._merge import Slot, SlotPoint
from mbench.challenge._partial_log import (
    PartialMergedLog,
    Refused,
    refused_by_predicate,
)
from mbench.challenge._recipes import LURE, Transition
from mbench.challenge._recorder import Recorder
from mbench.challenge._refusals import NearEditFailure, PlacementRefusal
from mbench.challenge._tails import (
    Off,
    SlotsShort,
    Unplaced,
    carriable,
    place_tail,
)
from mbench.challenge._targets import Candidate
from mbench.challenge._tries import Streams, retried
from mbench.core.folds.graph import fold_trace
from mbench.core.folds.registry import Registry
from mbench.core.legality.predicate import Refusal
from mbench.core.records.commands import InitCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import AcceptedCommand, InitEvent, IntentStep, Log
from mbench.core.regeneration_log import Level
from mbench.core.step_groups import boundaries
from mbench.core.values.factory import FillRefusal
from mbench.core.values.protocol import ValueClass
from mbench.packs.spec import InitAction, LoadedInitStep, LoadedPack

# An INIT step a lure may mirror: the step, numbered as instance 0.
type _Mirrorable = tuple[IntentStep, LoadedInitStep]


def place_lure(
    partial: PartialMergedLog,
    base: Log,
    pack: LoadedPack,
    target: Candidate,
    held: frozenset[ValueClass],
    most_edits: int,
    task_seed: int,
    recorder: Recorder,
    build: int = 0,
) -> NodeId | None:
    """One more lure of the named entity kept, its id; None if none goes."""

    # The lure holds none of the held values on the asked relation.

    (create,) = LURE.steps
    # The one transition a lure makes: an INIT of the named entity's type.
    assert create.transition is Transition.CREATE

    mirrorable = _mirrorable(pack, target.named_type)
    # A type whose every INIT links, or whose tail no lure can carry, takes
    # no lure; nor does a budget with no INIT slot left.
    if not mirrorable or partial.slots_left(create.slot) < 1:
        return None

    slot = partial.next_slot(create.slot)
    streams = Streams(task_seed, slot, pack, build)
    so_far = partial.placed().merged.log
    of_type = anchors(so_far, fold_trace(so_far.records, pack), pack)[
        target.named_type
    ]
    named = of_type[target.named]
    # An anchor part is written once, by the INIT, so an identifier held
    # anywhere in the history is held after any point.
    taken = _identifiers_held(so_far.accepted, pack, target.named_type, named)
    tried = (
        edit
        for edit in near_edits(named, streams.near)
        if edit.value not in taken.get(edit.part, frozenset())
    )
    failed: list[NearEditFailure] = []

    for edit in islice(tried, most_edits):
        mirrored, step = streams.mirror.choice(mirrorable)
        action = pack.action_types[step.action_type]
        assert isinstance(action, InitAction)
        # A value the INIT fixes is kept over the edit's.
        anchor = {
            part: action.fixes.get(part, value)
            for part, value in edited(named, edit).items()
        }

        if not in_near_zone(named, anchor):
            failed.append(NearEditFailure.NOT_NEAR)
            continue
        if any(in_same_zone(anchor, theirs) for theirs in of_type.values()):
            failed.append(NearEditFailure.SAME_ZONE)
            continue

        lure = _placed(
            partial,
            base,
            pack,
            target,
            held,
            anchor,
            _Binding(mirrored, step, slot),
            streams,
            recorder,
        )
        if not isinstance(lure, NearEditFailure):
            retried(recorder, Level.BINDING, failed, placed=True)
            return lure
        failed.append(lure)

    # No edit left to try, so the lure, and its target, fail.
    retried(recorder, Level.BINDING, failed, placed=False)

    return None


@dataclass(frozen=True)
class _Binding:
    """What a lure's INIT is bound to: the step it mirrors, and its slot."""

    # Numbered as instance 0: a run numbers it as its own.
    mirrored: IntentStep
    step: LoadedInitStep
    slot: Slot


def _placed(
    partial: PartialMergedLog,
    base: Log,
    pack: LoadedPack,
    target: Candidate,
    held: frozenset[ValueClass],
    anchor: AnchorValues,
    binding: _Binding,
    streams: Streams,
    recorder: Recorder,
) -> NodeId | NearEditFailure:
    """The lure with the anchor kept at the first point that takes it."""

    relation = target.holder.relation
    step = binding.step
    groups = boundaries(base, pack)
    refused: list[PlacementRefusal] = []

    for point in _points(groups, streams.sampler):
        run = partial.dry_run()
        registry = run.registry_at(point)
        avoid = held_later_per_relation(
            run.after(point), registry, pack, target.named_type
        )
        # `Off`: no value the held pair holds, so the lure stays one.
        avoid[relation] = avoid[relation] | held

        command = InitCommand(
            point.session,
            step.initiator,
            step.action_type,
            writes={},
            source=step.source,
        )
        filled = streams.factory.fill(command, registry, avoid, given=anchor)
        if filled is FillRefusal.EXCLUSION_LIST_EMPTY:
            recorder.placement_refused(PlacementRefusal.EXCLUSION_LIST_EMPTY)
            refused.append(PlacementRefusal.EXCLUSION_LIST_EMPTY)
            continue
        if isinstance(filled, FillRefusal):
            continue
        if isinstance(filled, Refusal):
            reason = refused_by_predicate(filled).reason
            recorder.placement_refused(reason)
            refused.append(reason)
            continue
        assert isinstance(filled, InitCommand)
        # An INIT that fixes the relation, or leaves it unwritten, makes no
        # lure: its value is no other answer.
        value = filled.writes.get(relation)
        if value is None or value in held:
            continue

        mirrored = IntentStep(
            binding.mirrored.intent, binding.mirrored.step, run.instance
        )
        outcome = run.step(point, binding.slot, filled, mirrored)
        if isinstance(outcome, Refused):
            recorder.placement_refused(outcome.reason)
            refused.append(outcome.reason)
            continue
        (event, *_) = outcome.accepted.records
        assert isinstance(event, InitEvent)

        # The recipe's steps are placed together: the INIT goes only with
        # its forced tail.
        tailed = place_tail(
            run,
            pack,
            pack.intents[mirrored.intent],
            groups,
            (point, event.new_id),
            Off(event.new_id, relation, held),
            streams.tail,
        )
        # A tail drawn with no slot left fails the binding at once: another
        # point would only draw again, toward the alternative that fits.
        if isinstance(tailed, SlotsShort):
            retried(recorder, Level.SESSION, refused, placed=False)
            return NearEditFailure.NO_SLOT_LEFT
        if isinstance(tailed, Unplaced):
            for reason in tailed.refused:
                recorder.placement_refused(reason)
            refused.extend(tailed.refused)
            continue

        partial.keep(tailed)
        retried(recorder, Level.SESSION, refused, placed=True)
        return event.new_id

    # Each try is either refused or kept, so an edit with no refusal reached
    # no check.
    if not refused:
        recorder.placement_refused(PlacementRefusal.NO_LEGAL_SESSION)
    retried(recorder, Level.SESSION, refused, placed=False)

    return NearEditFailure.UNPLACED


def _mirrorable(pack: LoadedPack, entity_type: str) -> list[_Mirrorable]:
    """The INIT steps of the type a lure may mirror, in a fixed order."""

    found: list[_Mirrorable] = []

    # A lure at hops 0 is bound to no other entity, so it mirrors a step
    # naming no link. Nothing is injected with it but its forced tail, so the
    # step starts its intent, alone in its step group.
    for intent in pack.intents.values():
        step = intent.steps[0]
        if (
            isinstance(step, LoadedInitStep)
            and pack.action_types[step.action_type].referent_type == entity_type
            and not step.links
            and intent.step_groups[0] == (0,)
            and carriable(intent)
        ):
            found.append((IntentStep(intent.name, 0, 0), step))

    return found


def _identifiers_held(
    history: tuple[AcceptedCommand, ...],
    pack: LoadedPack,
    entity_type: str,
    anchor: AnchorValues,
) -> Mapping[str, frozenset[ValueClass]]:
    """Per anchor part, the scoped identifiers the history holds in scope."""

    # Read from the start, so every entity a write names is made in it.
    return {
        part: held_later(history, Registry(), pack, entity_type, part)
        for part in anchor
    }


def _points(
    groups: Mapping[int, tuple[int, ...]], stream: random.Random
) -> Iterator[SlotPoint]:
    """Every slot point of the base, sessions and boundaries shuffled."""

    # An INIT that names no entity needs nothing live, so any session will
    # do, and any boundary in it.
    sessions = sorted(groups)
    stream.shuffle(sessions)

    for session in sessions:
        points = [SlotPoint(session, after) for after in groups[session]]
        stream.shuffle(points)
        yield from points
