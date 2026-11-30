import random
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import islice

from mbench.challenge._anchors import (
    Anchors,
    AnchorValues,
    Edit,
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
from mbench.challenge._paths import Paths
from mbench.challenge._recipes import (
    LURE,
    LURE_FAR_HOLDER,
    LURE_FRESH_HOLDER,
    Transition,
)
from mbench.challenge._recorder import Recorder
from mbench.challenge._refusals import (
    FarHolderFailure,
    NearEditFailure,
    PlacementRefusal,
)
from mbench.challenge._tails import (
    Off,
    SlotsShort,
    Unplaced,
    carriable,
    place_tail,
    tail_groups,
)
from mbench.challenge._targets import Candidate, noisy_lookalikes
from mbench.challenge._tries import Streams, retried
from mbench.config import ChallengeNumbers
from mbench.core.folds.graph import fold_trace
from mbench.core.folds.registry import Registry
from mbench.core.legality.predicate import Refusal
from mbench.core.records.commands import InitCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import AcceptedCommand, InitEvent, IntentStep, Log
from mbench.core.regeneration_log import Level, Outcome
from mbench.core.step_groups import boundaries
from mbench.core.values.factory import FillRefusal
from mbench.core.values.protocol import ValueClass
from mbench.packs.declared import Direction
from mbench.packs.spec import (
    Copy,
    InitAction,
    LoadedInitStep,
    LoadedIntent,
    LoadedPack,
)


@dataclass(frozen=True)
class _Arc:
    """An arc a lure may mirror, and its steps making the lure and its end."""

    # The first step, numbered as instance 0: a run numbers it as its own.
    mirrored: IntentStep
    step: LoadedInitStep
    # The step making the lure: the first, or a step of its forced tail.
    lure: LoadedInitStep
    # The role of the lure's path's end, whose pair it holds: the lure's own
    # at hops 0, and an existing role's for a far holder.
    end: str


@dataclass(frozen=True)
class _Lure:
    """What every try of one lure reads: its target and its slot's draws."""

    partial: PartialMergedLog
    base: Log
    pack: LoadedPack
    target: Candidate
    held: frozenset[ValueClass]
    named: AnchorValues
    of_type: Anchors
    slot: Slot
    streams: Streams
    recorder: Recorder


def place_lure(
    partial: PartialMergedLog,
    base: Log,
    pack: LoadedPack,
    target: Candidate,
    held: frozenset[ValueClass],
    numbers: ChallengeNumbers,
    task_seed: int,
    recorder: Recorder,
    build: int = 0,
) -> NodeId | None:
    """One more lure kept: the end of its path; None if none goes."""

    # The lure's end holds none of the held values on the asked relation.
    # Every recipe a lure may follow makes it in one INIT slot first.
    recipes = (LURE, LURE_FAR_HOLDER, LURE_FRESH_HOLDER)
    assert all(
        step.transition is Transition.CREATE
        for recipe in recipes
        for step in recipe.steps
    )
    kind = LURE.steps[0].slot
    if partial.slots_left(kind) < 1:
        return None

    slot = partial.next_slot(kind)
    so_far = partial.placed().merged.log
    of_type = anchors(so_far, fold_trace(so_far.records, pack), pack)[
        target.named_type
    ]
    lure = _Lure(
        partial,
        base,
        pack,
        target,
        held,
        of_type[target.named],
        of_type,
        slot,
        Streams(task_seed, slot, pack, build),
        recorder,
    )

    # Preferred at hops 1 where the pack has an arc to mirror; a holder
    # that fails is replaced, and with none left the lure takes a fresh one.
    far = _far_mirrorable(pack, target)
    if not far:
        return _placed_on_near_edits(lure, numbers.near_edits)
    end = _placed_on_far_holder(lure, far, numbers.far_holders)
    if end is not None:
        return end

    end = _placed_on_near_edits(lure, numbers.near_edits)
    recorder.retried(
        Level.BINDING,
        FarHolderFailure.FELL_BACK_TO_FRESH_HOLDER,
        Outcome.FAILED if end is None else Outcome.SUCCEEDED,
        # Another recipe changes the injection, which the challenge holds.
        changes_content=True,
    )

    return end


def _placed_on_near_edits(lure: _Lure, most_edits: int) -> NodeId | None:
    """The lure made with its own end, `LURE` or `LURE_FRESH_HOLDER`."""

    arcs = _mirrorable(lure.pack, lure.target)
    # A type no arc makes a lure of, or whose tail no lure can carry, takes
    # no lure.
    if not arcs:
        return None

    failed: list[NearEditFailure] = []

    for edit in islice(_untaken(lure, lure.streams.near), most_edits):
        arc = lure.streams.mirror.choice(arcs)
        anchor = _anchor(lure, arc, edit)
        if isinstance(anchor, NearEditFailure):
            failed.append(anchor)
            continue

        end = _placed(lure, anchor, arc, {})
        if not isinstance(end, NearEditFailure):
            retried(lure.recorder, Level.BINDING, failed, placed=True)
            return end
        failed.append(end)

    # No edit left to try, so the lure, and its target, fail.
    retried(lure.recorder, Level.BINDING, failed, placed=False)

    return None


def _placed_on_far_holder(
    lure: _Lure, arcs: Sequence[_Arc], most_holders: int
) -> NodeId | None:
    """The lure linked to a far holder, `LURE_FAR_HOLDER`; None if none took."""

    holders = _far_holders(lure)
    lure.streams.holders.shuffle(holders)
    # A holder that fails is no fault of its edit's, so each holder takes
    # the next edit, and the first again once all are taken.
    edits = list(_untaken(lure, lure.streams.far_edits))
    failed: list[FarHolderFailure] = []

    for index, holder in enumerate(holders[:most_holders]):
        arc = lure.streams.mirror.choice(arcs)
        anchor = _first_anchor(lure, arc, edits[index:] + edits[:index])
        if anchor is None:
            continue

        end = _placed(lure, anchor, arc, {arc.end: holder})
        if not isinstance(end, NearEditFailure):
            retried(lure.recorder, Level.BINDING, failed, placed=True)
            return end
        failed.append(_FAR_FAILURES[end])

    retried(lure.recorder, Level.BINDING, failed, placed=False)

    return None


def _first_anchor(
    lure: _Lure, arc: _Arc, edits: Sequence[Edit]
) -> AnchorValues | None:
    """The first edit's anchor that names a lookalike; None if none does."""

    # An edit that names no lookalike is no try of a holder.
    for edit in edits:
        anchor = _anchor(lure, arc, edit)
        if not isinstance(anchor, NearEditFailure):
            return anchor

    return None


# A far holder's tries fail as a near edit's do, under reasons of their own.
_FAR_FAILURES = {
    NearEditFailure.UNPLACED: FarHolderFailure.HOLDER_UNPLACED,
    NearEditFailure.NO_SLOT_LEFT: FarHolderFailure.HOLDER_NO_SLOT_LEFT,
}


def _untaken(lure: _Lure, stream: random.Random) -> Iterator[Edit]:
    """The named anchor's near edits, in the stream's order, none held."""

    # An anchor part is written once, by the INIT, so an identifier held
    # anywhere in the history is held after any point.
    so_far = lure.partial.placed().merged.log
    taken = _identifiers_held(
        so_far.accepted, lure.pack, lure.target.named_type, lure.named
    )

    return (
        edit
        for edit in near_edits(lure.named, stream)
        if edit.value not in taken.get(edit.part, frozenset())
    )


def _anchor(
    lure: _Lure, arc: _Arc, edit: Edit
) -> AnchorValues | NearEditFailure:
    """The anchor the lure is given for the edit; why none, if none."""

    named = lure.named
    action = lure.pack.action_types[arc.lure.action_type]
    assert isinstance(action, InitAction)
    # A value the INIT fixes is kept over the edit's. One it derives is
    # chosen by the type of the lure's end, the held entity's, and so is
    # the named entity's.
    anchor = {
        part: action.fixes.get(
            part, named[part] if part in action.derives else value
        )
        for part, value in edited(named, edit).items()
    }

    if not in_near_zone(named, anchor):
        return NearEditFailure.NOT_NEAR
    if any(in_same_zone(anchor, theirs) for theirs in lure.of_type.values()):
        return NearEditFailure.SAME_ZONE

    return {
        part: value
        for part, value in anchor.items()
        if part not in action.derives
    }


def _placed(
    lure: _Lure,
    anchor: AnchorValues,
    arc: _Arc,
    bound: Mapping[str, NodeId],
) -> NodeId | NearEditFailure:
    """The lure's end, the lure given the anchor, kept at the first point."""

    # A far holder is bound up front, so its role is filled before the
    # first step and its tail run.
    partial, pack, streams = lure.partial, lure.pack, lure.streams
    recorder, held = lure.recorder, lure.held
    relation = lure.target.holder.relation
    step = arc.step
    # At hops 0 the first step makes the lure, which is its own end; at
    # hops 1 it makes one of the two, and its tail the other, or the lure
    # alone, linked to a far holder.
    makes_lure = arc.lure is step
    makes_end = arc.end == step.creates
    groups = boundaries(lure.base, pack)
    refused: list[PlacementRefusal] = []

    for point in _points(groups, streams.sampler):
        run = partial.dry_run()
        registry = run.registry_at(point)
        entity_type = pack.action_types[step.action_type].referent_type
        avoid = held_later_per_relation(
            run.after(point), registry, pack, entity_type
        )
        # `Off`: no value the held pair holds, so the lure stays one.
        if makes_end:
            avoid[relation] = avoid[relation] | held

        command = InitCommand(
            point.session,
            step.initiator,
            step.action_type,
            writes={},
            source=step.source,
            links={link: bound[role] for link, role in step.links.items()},
            filters=step.filters,
        )
        filled = streams.factory.fill(
            command, registry, avoid, given=anchor if makes_lure else None
        )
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
        if makes_end:
            value = filled.writes.get(relation)
            if value is None or value in held:
                continue

        mirrored = IntentStep(
            arc.mirrored.intent, arc.mirrored.step, run.instance
        )
        outcome = run.step(point, lure.slot, filled, mirrored)
        if isinstance(outcome, Refused):
            recorder.placement_refused(outcome.reason)
            refused.append(outcome.reason)
            continue
        (event, *_) = outcome.accepted.records
        assert isinstance(event, InitEvent)

        # The recipe's steps are placed together: the INIT goes only with
        # its forced tail, which at hops 1 may make the recipe's other
        # entity.
        tailed = place_tail(
            run,
            pack,
            pack.intents[mirrored.intent],
            groups,
            (point, event.new_id),
            Off(arc.end, relation, held),
            streams.tail,
            {} if makes_lure else {arc.lure.creates: anchor},
            bound,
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
        # A tail whose window lies past the last session leaves the arc
        # undone, and at hops 1 one of the lure and its end unmade.
        end = tailed.roles.get(arc.end)
        if end is None or arc.lure.creates not in tailed.roles:
            continue

        partial.keep(tailed.run)
        retried(recorder, Level.SESSION, refused, placed=True)
        return end

    # Each try is either refused or kept, so an edit with no refusal reached
    # no check.
    if not refused:
        recorder.placement_refused(PlacementRefusal.NO_LEGAL_SESSION)
    retried(recorder, Level.SESSION, refused, placed=False)

    return NearEditFailure.UNPLACED


def _far_holders(lure: _Lure) -> list[NodeId]:
    """The backbone's entities a lure may link to as its far holder."""

    target, pack = lure.target, lure.pack
    holder = target.holder
    so_far = lure.partial.placed().merged.log
    graph = fold_trace(so_far.records, pack)
    paths = Paths(graph)
    # Every entity on the named entity's path or a lure's, injected lures'
    # included. A far holder is none of them, and in no near or same zone of
    # any of them of its type.
    lookalikes = noisy_lookalikes(
        target, so_far, graph, pack, _injected(lure.partial)
    )
    on_paths = {target.named, holder.entity} | {
        entity
        for lookalike in lookalikes
        for entity in (lookalike.entity, lookalike.end)
        if entity is not None
    }
    of_holder_type = anchors(so_far, graph, pack).get(holder.type, {})
    close = [of_holder_type[e] for e in on_paths if e in of_holder_type]
    found: list[NodeId] = []

    # The backbone's, by creation: the base's order is fixed before any draw.
    for record in lure.base.records:
        if not isinstance(record, InitEvent):
            continue
        entity = record.new_id
        if paths.type_of(entity) != holder.type or entity in on_paths:
            continue
        mine = of_holder_type.get(entity)
        if mine is not None and any(
            in_near_zone(mine, theirs) or in_same_zone(mine, theirs)
            for theirs in close
        ):
            continue
        # A value the held pair holds, or none at all, would make no lure.
        values = {
            node.value for node in graph.update_chain((entity, holder.relation))
        }
        if not values or not values.isdisjoint(lure.held):
            continue
        found.append(entity)

    return found


def _injected(partial: PartialMergedLog) -> frozenset[NodeId]:
    """Every entity the injections kept so far made."""

    return frozenset(
        record.new_id
        for injection in partial.placed().injections
        for record in injection.accepted.records
        if isinstance(record, InitEvent)
    )


def _far_mirrorable(pack: LoadedPack, target: Candidate) -> list[_Arc]:
    """The arcs a lure on a far holder may mirror, in a fixed order."""

    # Only a hop whose link leaves the lure: an existing holder's links are
    # written, and no new entity can be linked to by one. So the source the
    # lure adds to its holder is on no backward hop a path walks, and every
    # hop stays single-valued.
    if not target.path:
        return []
    (hop,) = target.path
    if hop.direction is not Direction.FORWARD:
        return []

    found: list[_Arc] = []
    holder_type = target.holder.type

    # The lure's INIT links to the holder alone, bound up front by a role of
    # the holder's type. Nothing is injected with it but its forced tail,
    # so the step is first in its arc and alone in its step group.
    for intent in pack.intents.values():
        step = intent.steps[0]
        if not (
            isinstance(step, LoadedInitStep)
            and pack.action_types[step.action_type].referent_type
            == target.named_type
            and intent.step_groups[0] == (0,)
        ):
            continue
        role = step.links.get(hop.link)
        bound = None if role is None else intent.roles.get(role)
        if (
            role is None
            or dict(step.links) != {hop.link: role}
            or bound is None
            or bound.entity_type != holder_type
            or bound.each
            or not carriable(intent, frozenset({role}))
            # An anchor part the lure copies from its holder would be no
            # edit of the named entity's.
            or _copies_anchor(pack, target, step)
        ):
            continue
        found.append(_Arc(IntentStep(intent.name, 0, 0), step, step, role))

    return found


def _mirrorable(pack: LoadedPack, target: Candidate) -> list[_Arc]:
    """The arcs a lure of the target may mirror, in a fixed order."""

    # The lure and, at hops 1, its new end are bound to no other entity, so
    # the arc's first step names no link. Nothing is injected with it but
    # its forced tail, so the step is alone in its step group.
    found: list[_Arc] = []
    first_type = _first_type(target)

    for intent in pack.intents.values():
        step = intent.steps[0]
        if not (
            isinstance(step, LoadedInitStep)
            and pack.action_types[step.action_type].referent_type == first_type
            and not step.links
            and intent.step_groups[0] == (0,)
            and carriable(intent)
        ):
            continue
        mirrored = IntentStep(intent.name, 0, 0)
        if not target.path:
            found.append(_Arc(mirrored, step, step, step.creates))
            continue
        other = _other(pack, target, intent, step)
        if other is None:
            continue
        # Forward, the lure's link leaves it for its end; backward, its
        # end's link leaves the end for it.
        (hop,) = target.path
        arc = (
            _Arc(mirrored, step, other, step.creates)
            if hop.direction is Direction.FORWARD
            else _Arc(mirrored, step, step, other.creates)
        )
        # An anchor part the lure copies from its new end would be no edit
        # of the named entity's.
        if not _copies_anchor(pack, target, arc.lure):
            found.append(arc)

    return found


def _first_type(target: Candidate) -> str:
    """The type of the entity a lure's recipe makes first."""

    # The entity the hop's link leaves is made on the other, so second.
    if target.path:
        (hop,) = target.path
        if hop.direction is Direction.FORWARD:
            return target.holder.type

    return target.named_type


def _other(
    pack: LoadedPack,
    target: Candidate,
    intent: LoadedIntent,
    first: LoadedInitStep,
) -> LoadedInitStep | None:
    """The forced tail's INIT making the lure's other entity, on the first."""

    (hop,) = target.path
    other_type = (
        target.named_type
        if hop.direction is Direction.FORWARD
        else target.holder.type
    )

    # Linked to the first by the hop's link alone, so it needs no other
    # binding; a `one_of` might not make it.
    for group in tail_groups(intent):
        for number in intent.step_groups[group]:
            step = intent.steps[number]
            if (
                isinstance(step, LoadedInitStep)
                and pack.action_types[step.action_type].referent_type
                == other_type
                and dict(step.links) == {hop.link: first.creates}
            ):
                return step

    return None


def _copies_anchor(
    pack: LoadedPack, target: Candidate, step: LoadedInitStep
) -> bool:
    """Whether the INIT copies a part of the named type's anchor."""

    action = pack.action_types[step.action_type]
    assert isinstance(action, InitAction)
    anchor = pack.entity_types[target.named_type].anchor

    return any(isinstance(action.derives.get(part), Copy) for part in anchor)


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
