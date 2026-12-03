import functools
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
from mbench.challenge._days import WrittenDay, days_on
from mbench.challenge._far import OnPaths, far_from, on_paths, too_close
from mbench.challenge._ladder import (
    FAR_FAILURES,
    Kept,
    Skipped,
    Stopped,
    alternatives,
    fall_back,
)
from mbench.challenge._merge import Slot, SlotPoint, made
from mbench.challenge._partial_log import DryRun, PartialMergedLog, Refused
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
from mbench.challenge._session_level import (
    SessionLevel,
    Tried,
    Unplaced,
    init_command,
    triaged,
)
from mbench.challenge._streams import Streams
from mbench.challenge._tails import Off, SlotsShort, place_tail
from mbench.challenge._targets import Candidate
from mbench.config import ChallengeNumbers
from mbench.core.folds.graph import fold_trace
from mbench.core.folds.registry import Registry
from mbench.core.recipes import RecipeName
from mbench.core.records.commands import InitCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import AcceptedCommand, InitEvent, IntentStep, Log
from mbench.core.regeneration_log import Level
from mbench.core.values.protocol import ValueClass
from mbench.packs.shapes import Arc, arcs, end_makers
from mbench.packs.spec import InitAction, LoadedInitStep, LoadedPack


@dataclass(frozen=True)
class _Lure:
    """What every try of one lure reads: its target and its slot's draws."""

    partial: PartialMergedLog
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
    # The held pair's days, where the relation is a day offset: the end's
    # day is kept off them inside the date problem, so `held` is left empty
    # and no offset is avoided. None for any other relation, and for decoys.
    held_days: tuple[WrittenDay, ...] | None = None


def place_lure(
    partial: PartialMergedLog,
    target: Candidate,
    held: frozenset[ValueClass],
    numbers: ChallengeNumbers,
    recorder: Recorder,
    build: int = 0,
) -> NodeId | None:
    """One more lure kept: the end of its path; None if none goes."""

    # A day offset is kept off gold's by its day, not its offset.
    held_days = days_on(
        partial.graph(), (target.holder.entity, target.holder.relation)
    )
    lure = _lure(
        partial,
        target,
        held if held_days is None else frozenset(),
        build=build,
        keep_far=True,
        held_days=held_days,
    )
    if lure is None:
        return None

    # Preferred at hops 1 where the pack enables it; a holder that fails is
    # replaced, and with none left the lure takes a fresh one.
    on_far_holder = LURE_FAR_HOLDER.name, target.binding_type
    if on_far_holder not in partial.pack.enabled_recipes:
        return _placed_on_near_edits(lure, numbers.near_edits, recorder)
    end = _placed_on_far_holder(
        lure,
        arcs(partial.pack, *on_far_holder),
        numbers.far_holders,
        recorder,
    )
    if end is not None:
        return end

    return fall_back(
        recorder,
        Level.BINDING,
        FarHolderFailure.FELL_BACK_TO_FRESH_HOLDER,
        lambda: _placed_on_near_edits(lure, numbers.near_edits, recorder),
    )


def place_decoy_lure(
    partial: PartialMergedLog,
    binding: Candidate,
    recipe: RecipeName,
    held: frozenset[ValueClass],
    numbers: ChallengeNumbers,
    streams: Streams,
    recorder: Recorder,
) -> NodeId | None:
    """A lookalike of the binding's named entity by the recipe; None if none."""

    # The binding is a far one, so the lookalike is a decoy: the recipe on
    # it, with no fallback to another, `held` the target's values it stays
    # off, and `streams` its binding's draws for the slot it fills.

    lure = _lure(partial, binding, held, streams=streams, keep_far=False)
    if lure is None:
        return None

    if recipe is RecipeName.LURE_FAR_HOLDER:
        mirrorable = arcs(partial.pack, recipe, binding.binding_type)
        return _placed_on_far_holder(
            lure, mirrorable, numbers.far_holders, recorder
        )

    # At hops 0 `LURE`, at hops 1 `LURE_FRESH_HOLDER`.
    assert recipe is (LURE if not binding.path else LURE_FRESH_HOLDER).name

    return _placed_on_near_edits(lure, numbers.near_edits, recorder)


def _lure(
    partial: PartialMergedLog,
    target: Candidate,
    held: frozenset[ValueClass],
    *,
    keep_far: bool,
    streams: Streams | None = None,
    build: int = 0,
    held_days: tuple[WrittenDay, ...] | None = None,
) -> _Lure | None:
    """What every try of a lure of the target reads; None with no slot left."""

    # The lure's end holds none of the held values on the asked relation.
    # Every recipe a lure may follow makes it in one INIT slot first, and
    # draws from the log's streams for it unless given a decoy's.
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
    of_type = partial.anchors()[target.named_type]

    return _Lure(
        partial,
        target,
        held,
        of_type[target.named],
        of_type,
        # Read anew for each lure, so a later one stays far from an earlier
        # one's holder.
        on_paths(target, partial),
        keep_far,
        slot,
        partial.streams(slot, build) if streams is None else streams,
        held_days,
    )


def _placed_on_near_edits(
    lure: _Lure, most_edits: int, recorder: Recorder
) -> NodeId | None:
    """The lure made with its own end, `LURE` or `LURE_FRESH_HOLDER`."""

    target, pack = lure.target, lure.partial.pack
    recipe = LURE if not target.path else LURE_FRESH_HOLDER
    # A binding type no intent has the recipe's shape for takes no lure.
    made_with_end = recipe.name, target.binding_type
    if made_with_end not in pack.enabled_recipes:
        return None
    mirrorable = arcs(pack, *made_with_end)
    # An end made on a held value is no lure at any point, so with no other
    # arc no edit is worth a walk.
    relation = target.holder.relation
    if all(_ends_on_held(pack, arc, relation, lure.held) for arc in mirrorable):
        return None

    # No edit left to try fails the lure, and its target.
    return alternatives(
        recorder,
        Level.BINDING,
        (
            functools.partial(_on_near_edit, lure, mirrorable, edit, recorder)
            for edit in islice(_untaken(lure, lure.streams.near), most_edits)
        ),
    )


def _on_near_edit(
    lure: _Lure, mirrorable: Sequence[Arc], edit: Edit, recorder: Recorder
) -> NodeId | NearEditFailure:
    """The lure tried on the near edit: its end, or why not."""

    arc = lure.streams.mirror.choice(mirrorable)
    anchor = _anchor(lure, arc, edit)
    if isinstance(anchor, NearEditFailure):
        return anchor

    return _placed(lure, anchor, arc, {}, recorder)


def _ends_on_held(
    pack: LoadedPack, arc: Arc, relation: str, held: frozenset[ValueClass]
) -> bool:
    """Whether each INIT making the arc's end fixes the relation as held."""

    makers = end_makers(pack, arc)

    return bool(makers) and all(
        _fixed(pack, step).get(relation) in held for step in makers
    )


def _fixed(pack: LoadedPack, step: LoadedInitStep) -> Mapping[str, ValueClass]:
    """The values the step's INIT writes whatever the command."""

    action = pack.action_types[step.action_type]
    assert isinstance(action, InitAction)

    return action.fixes


def _placed_on_far_holder(
    lure: _Lure,
    mirrorable: Sequence[Arc],
    most_holders: int,
    recorder: Recorder,
) -> NodeId | None:
    """The lure linked to a far holder, `LURE_FAR_HOLDER`; None if none took."""

    holders = _far_holders(lure)
    lure.streams.holders.shuffle(holders)
    # A holder that fails is no fault of its edit's, so each holder takes
    # the next edit, and the first again once all are taken.
    edits = list(_untaken(lure, lure.streams.far_edits))

    return alternatives(
        recorder,
        Level.BINDING,
        (
            functools.partial(
                _on_far_holder,
                lure,
                mirrorable,
                (holder, edits[index:] + edits[:index]),
                recorder,
            )
            for index, holder in enumerate(holders[:most_holders])
        ),
    )


def _on_far_holder(
    lure: _Lure,
    mirrorable: Sequence[Arc],
    holding: tuple[NodeId, Sequence[Edit]],
    recorder: Recorder,
) -> NodeId | FarHolderFailure | Skipped:
    """The lure tried on the far holder: its end, or why not."""

    # `holding` is the holder, and the edits it tries in order.
    holder, edits = holding
    arc = lure.streams.mirror.choice(mirrorable)
    anchor = _first_anchor(lure, arc, edits)
    if anchor is None:
        return Skipped.SKIPPED

    end = _placed(lure, anchor, arc, {arc.end: holder}, recorder)

    return FAR_FAILURES[end] if isinstance(end, NearEditFailure) else end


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


def _untaken(lure: _Lure, stream: random.Random) -> Iterator[Edit]:
    """The named anchor's near edits, in the stream's order, none held."""

    # An anchor part is written once, by the INIT, so an identifier held
    # anywhere in the history is held after any point.
    partial = lure.partial
    taken = _identifiers_held(
        partial.merged().log.accepted,
        partial.pack,
        lure.target.named_type,
        lure.named,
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
    action = lure.partial.pack.action_types[arc.lure.action_type]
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
    recorder: Recorder,
) -> NodeId | NearEditFailure:
    """The lure's end, the lure given the anchor, kept at the first point."""

    # A far holder is bound up front, so its role is filled before the
    # first step and its tail run.
    level = SessionLevel.on(lure.partial, lure.streams)

    # An INIT that names no entity needs nothing live, so any session will
    # do, and any boundary in it.
    kept = level.walk(
        sorted(lure.partial.boundaries),
        lambda point, run: _tried(lure, anchor, arc, bound, point, run),
    )
    level.settle(recorder, kept)

    if isinstance(kept, Kept):
        return kept.value
    if isinstance(kept, Stopped):
        return kept.why
    return NearEditFailure.UNPLACED


def _tried(
    lure: _Lure,
    anchor: AnchorValues,
    arc: Arc,
    bound: Mapping[str, NodeId],
    point: SlotPoint,
    run: DryRun,
) -> Tried[NodeId, NearEditFailure]:
    """The lure and its tail tried at the point: the lure's end, if kept."""

    pack, streams, held = lure.partial.pack, lure.streams, lure.held
    relation = lure.target.holder.relation
    step = arc.step
    # At hops 0 the first step makes the lure, which is its own end; at
    # hops 1 it makes one of the two, and its tail the other, or the lure
    # alone, linked to a far holder.
    makes_lure = arc.lure is step
    makes_end = arc.end == step.creates

    registry = run.registry_at(point)
    entity_type = pack.action_types[step.action_type].referent_type
    avoid = held_later_per_relation(
        run.after(point), registry, pack, entity_type
    )
    # `Off`: no value the held pair holds, so the lure stays one.
    if makes_end:
        avoid[relation] = avoid[relation] | held

    filled = triaged(
        streams.factory.fill(
            init_command(step, point, bound),
            registry,
            avoid,
            given=anchor if makes_lure else None,
        )
    )
    if isinstance(filled, Refused | Skipped):
        return filled
    assert isinstance(filled, InitCommand)
    # An INIT that fixes the relation, or leaves it unwritten, makes no
    # lure: its value is no other answer.
    if makes_end:
        value = filled.writes.get(relation)
        if value is None or value in held:
            return Skipped.SKIPPED

    mirrored = IntentStep(arc.mirrored.intent, arc.mirrored.step, run.instance)
    outcome = run.step(point, lure.slot, filled, mirrored)
    if isinstance(outcome, Refused):
        return outcome
    (event, *_) = outcome.accepted.records
    assert isinstance(event, InitEvent)

    # The recipe's steps are placed together: the INIT goes only with its
    # forced tail, which at hops 1 may make the recipe's other entity.
    tailed = place_tail(
        run,
        pack,
        pack.intents[mirrored.intent],
        lure.partial.boundaries,
        (point, event.new_id),
        Off(arc.end, relation, held),
        streams.tail,
        {} if makes_lure else {arc.lure.creates: anchor},
        bound,
    )
    # A tail drawn with no slot left fails the binding at once: another
    # point would only draw again, toward the alternative that fits.
    if isinstance(tailed, SlotsShort):
        return Stopped(NearEditFailure.NO_SLOT_LEFT)
    if isinstance(tailed, Unplaced):
        return tailed
    # A tail whose window lies past the last session leaves the arc
    # undone, and at hops 1 one of the lure and its end unmade.
    end = tailed.roles.get(arc.end)
    lure_made = tailed.roles.get(arc.lure.creates)
    if end is None or lure_made is None:
        return Skipped.SKIPPED
    # Any other entity it makes near a path would be a lookalike the cell
    # doesn't count: the factory draws it anew at the next point.
    if lure.keep_far and too_close(
        _anchors_of(tailed.run.merged().log, pack),
        made(tailed.run.injections) - {lure_made},
        lure.paths.anchors,
    ):
        return Refused(PlacementRefusal.ANCHOR_TOO_CLOSE)
    # Its day, the end's own or a far holder's, kept off the held pair's.
    if lure.held_days is not None:
        refused = tailed.run.keep_apart((end, relation), lure.held_days)
        if refused is not None:
            return refused

    return Kept(tailed.run, end)


def _far_holders(lure: _Lure) -> list[NodeId]:
    """The backbone's entities a lure may link to as its far holder."""

    partial, holder = lure.partial, lure.target.holder
    paths = Paths(partial.graph())
    # A far holder is on no path, the named entity's nor a lookalike's, and
    # in no near or same zone of any of them of its type.
    of_holder_type = partial.anchors().get(holder.type, {})
    close = lure.paths.anchors.get(holder.type, ())
    found: list[NodeId] = []
    graph = partial.graph()
    problem = partial.date_problem()

    # The backbone's, by creation: the base's order is fixed before any draw.
    for record in partial.base.records:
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
        values = partial.values_on((entity, holder.relation))
        if not values or not values.isdisjoint(lure.held):
            continue
        # A day pinned to one the held pair holds can't be kept off it.
        days = days_on(graph, (entity, holder.relation))
        if (
            lure.held_days is not None
            and days is not None
            and problem.holds_a_day(days, lure.held_days)
        ):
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


def _anchors_of(log: Log, pack: LoadedPack) -> Mapping[str, Anchors]:
    """Per nameable type, each entity's anchor in a run's merged log."""

    return anchors(log, fold_trace(log.records, pack), pack)
