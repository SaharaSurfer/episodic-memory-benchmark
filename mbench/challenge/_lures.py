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
from mbench.challenge._far import OnPaths, far_from, made, on_paths, too_close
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
    place_tail,
)
from mbench.challenge._targets import Candidate
from mbench.challenge._tries import Streams, retried
from mbench.config import ChallengeNumbers
from mbench.core.folds.graph import fold_trace
from mbench.core.folds.registry import Registry
from mbench.core.legality.predicate import Refusal
from mbench.core.recipes import RecipeName
from mbench.core.records.commands import InitCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import AcceptedCommand, InitEvent, IntentStep, Log
from mbench.core.regeneration_log import Level, Outcome
from mbench.core.step_groups import boundaries
from mbench.core.values.factory import FillRefusal
from mbench.core.values.protocol import ValueClass
from mbench.packs.shapes import Arc, arcs
from mbench.packs.spec import InitAction, LoadedPack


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
    # The entities on the target's path or a lookalike's, as kept so far.
    paths: OnPaths
    # Whether every entity it makes, besides the lure, has a far anchor: a
    # decoy's are tested once the decoy is placed whole.
    keep_far: bool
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

    lure = _lure(
        partial,
        base,
        pack,
        target,
        held,
        task_seed,
        recorder,
        build,
        keep_far=True,
    )
    if lure is None:
        return None

    # Preferred at hops 1 where the pack enables it; a holder that fails is
    # replaced, and with none left the lure takes a fresh one.
    on_far_holder = LURE_FAR_HOLDER.name, target.binding_type
    if on_far_holder not in pack.enabled_recipes:
        return _placed_on_near_edits(lure, numbers.near_edits)
    end = _placed_on_far_holder(
        lure, arcs(pack, *on_far_holder), numbers.far_holders
    )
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


def place_decoy_lure(
    partial: PartialMergedLog,
    base: Log,
    pack: LoadedPack,
    binding: Candidate,
    recipe: RecipeName,
    held: frozenset[ValueClass],
    numbers: ChallengeNumbers,
    task_seed: int,
    recorder: Recorder,
    build: int,
) -> NodeId | None:
    """A lookalike of the binding's named entity by the recipe; None if none."""

    # The binding is a far one, so the lookalike is a decoy: the recipe on
    # it, with no fallback to another, and `held` the target's values it
    # stays off.

    lure = _lure(
        partial,
        base,
        pack,
        binding,
        held,
        task_seed,
        recorder,
        build,
        keep_far=False,
    )
    if lure is None:
        return None

    if recipe is RecipeName.LURE_FAR_HOLDER:
        mirrorable = arcs(pack, recipe, binding.binding_type)
        return _placed_on_far_holder(lure, mirrorable, numbers.far_holders)

    # At hops 0 `LURE`, at hops 1 `LURE_FRESH_HOLDER`.
    assert recipe is (LURE if not binding.path else LURE_FRESH_HOLDER).name

    return _placed_on_near_edits(lure, numbers.near_edits)


def _lure(
    partial: PartialMergedLog,
    base: Log,
    pack: LoadedPack,
    target: Candidate,
    held: frozenset[ValueClass],
    task_seed: int,
    recorder: Recorder,
    build: int,
    *,
    keep_far: bool,
) -> _Lure | None:
    """What every try of a lure of the target reads; None with no slot left."""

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
    placed = partial.placed()
    so_far = placed.merged.log
    graph = fold_trace(so_far.records, pack)
    of_type = anchors(so_far, graph, pack)[target.named_type]
    # Read anew for each lure, so a later one stays far from an earlier
    # one's holder.
    paths = on_paths(target, so_far, graph, pack, made(placed.injections))

    return _Lure(
        partial,
        base,
        pack,
        target,
        held,
        of_type[target.named],
        of_type,
        paths,
        keep_far,
        slot,
        Streams(task_seed, slot, pack, build),
        recorder,
    )


def _placed_on_near_edits(lure: _Lure, most_edits: int) -> NodeId | None:
    """The lure made with its own end, `LURE` or `LURE_FRESH_HOLDER`."""

    target, pack = lure.target, lure.pack
    recipe = LURE if not target.path else LURE_FRESH_HOLDER
    # A binding type no intent has the recipe's shape for takes no lure.
    made_with_end = recipe.name, target.binding_type
    if made_with_end not in pack.enabled_recipes:
        return None
    mirrorable = arcs(pack, *made_with_end)

    failed: list[NearEditFailure] = []

    for edit in islice(_untaken(lure, lure.streams.near), most_edits):
        arc = lure.streams.mirror.choice(mirrorable)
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
    lure: _Lure, mirrorable: Sequence[Arc], most_holders: int
) -> NodeId | None:
    """The lure linked to a far holder, `LURE_FAR_HOLDER`; None if none took."""

    holders = _far_holders(lure)
    lure.streams.holders.shuffle(holders)
    # A holder that fails is no fault of its edit's, so each holder takes
    # the next edit, and the first again once all are taken.
    edits = list(_untaken(lure, lure.streams.far_edits))
    failed: list[FarHolderFailure] = []

    for index, holder in enumerate(holders[:most_holders]):
        arc = lure.streams.mirror.choice(mirrorable)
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
    lure: _Lure, arc: Arc, edits: Sequence[Edit]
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
    lure: _Lure, arc: Arc, edit: Edit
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
    arc: Arc,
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
        lure_made = tailed.roles.get(arc.lure.creates)
        if end is None or lure_made is None:
            continue
        # Any other entity it makes near a path would be a lookalike the
        # cell doesn't count: the factory draws it anew at the next point.
        if lure.keep_far and too_close(
            tailed.run.merged().log,
            pack,
            made(tailed.run.injections) - {lure_made},
            lure.paths.anchors,
        ):
            recorder.placement_refused(PlacementRefusal.ANCHOR_TOO_CLOSE)
            refused.append(PlacementRefusal.ANCHOR_TOO_CLOSE)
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
    # A far holder is on no path, the named entity's nor a lookalike's, and
    # in no near or same zone of any of them of its type.
    of_holder_type = anchors(so_far, graph, pack).get(holder.type, {})
    close = lure.paths.anchors.get(holder.type, ())
    found: list[NodeId] = []

    # The backbone's, by creation: the base's order is fixed before any draw.
    for record in lure.base.records:
        if not isinstance(record, InitEvent):
            continue
        entity = record.new_id
        if paths.type_of(entity) != holder.type:
            continue
        if entity in lure.paths.entities:
            continue
        if not far_from(of_holder_type.get(entity, {}), close):
            continue
        # A value the held pair holds, or none at all, would make no lure.
        values = {
            node.value for node in graph.update_chain((entity, holder.relation))
        }
        if not values or not values.isdisjoint(lure.held):
            continue
        found.append(entity)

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
