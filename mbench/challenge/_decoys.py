import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from mbench.challenge._anchors import (
    AnchorValues,
    anchors,
    in_near_zone,
    in_same_zone,
)
from mbench.challenge._avoid import held_later_per_relation
from mbench.challenge._extensions import (
    place_extension,
    shuffled_points,
    top_up_pair,
)
from mbench.challenge._lures import place_decoy_lure
from mbench.challenge._merge import Injection, Slot, SlotKind
from mbench.challenge._partial_log import (
    Decoy,
    PartialMergedLog,
    Refused,
    refused_by_predicate,
)
from mbench.challenge._paths import Paths
from mbench.challenge._recipes import (
    LURE,
    LURE_FAR_HOLDER,
    LURE_FRESH_HOLDER,
    LURE_UPDATE,
    TOP_UP,
    Recipe,
)
from mbench.challenge._recorder import Recorder
from mbench.challenge._refusals import DecoyFailure, PlacementRefusal
from mbench.challenge._targets import Candidate, candidates, noisy_lookalikes
from mbench.challenge._tries import Streams, retried
from mbench.config import ChallengeNumbers
from mbench.core.folds.graph import Graph, fold_trace
from mbench.core.legality.predicate import Refusal
from mbench.core.recipes import RecipeName
from mbench.core.records.commands import InitCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import (
    InitEvent,
    IntentStep,
    Log,
    MutateEvent,
)
from mbench.core.records.seeds import fork_seed, fork_stream
from mbench.core.regeneration_log import Level
from mbench.core.step_groups import boundaries
from mbench.core.values.factory import FillRefusal
from mbench.core.values.protocol import ValueClass
from mbench.packs.decoys import alone
from mbench.packs.spec import (
    DecoyEntry,
    LoadedInitStep,
    LoadedPack,
    SingleInit,
)

# The recipes whose decoy forms fill update and INIT slots, by name.
_RECIPES: Mapping[RecipeName, Recipe] = {
    recipe.name: recipe
    for recipe in (
        TOP_UP,
        LURE,
        LURE_FAR_HOLDER,
        LURE_FRESH_HOLDER,
        LURE_UPDATE,
    )
}

# Least flexible first: an INIT's forced tail may take update slots, which
# the update decoys then leave it.
_KINDS = (SlotKind.INIT, SlotKind.UPDATE)


@dataclass(frozen=True)
class _Far:
    """What every decoy of one placement is kept away from, read once."""

    # Every entity on the named entity's path or a lookalike's, and every
    # entity within the config's radius of structural links of one.
    near_paths: frozenset[NodeId]
    # Per nameable type, the anchors of the entities on those paths.
    path_anchors: Mapping[str, tuple[AnchorValues, ...]]
    # The backbone's entities outside `near_paths` whose anchors are far
    # from every path anchor of their type, by creation.
    entities: tuple[NodeId, ...]
    # Every candidate pair at hops 0 and 1 whose named entity is far, the
    # bindings a decoy's recipe may take.
    bindings: tuple[Candidate, ...]


def place_decoys(
    partial: PartialMergedLog,
    base: Log,
    pack: LoadedPack,
    target: Candidate,
    held: frozenset[ValueClass],
    numbers: ChallengeNumbers,
    task_seed: int,
    attempt_seed: int,
    recorder: Recorder,
) -> tuple[Decoy, ...]:
    """Every decoy drawn, each taking its slots or leaving one empty."""

    # `held` is every value the held pair holds, which a recipe's `Off`
    # keeps a decoy off as it keeps a lure. The entry a decoy draws comes
    # from the task seed, so it says nothing of how often the cell failed;
    # where it goes, from the attempt's, as every placement. What decoys
    # keep away from is read once, at the first draw: a decoy touches no
    # path, so it changes none, and a pack with no mix needs none of it.
    far: _Far | None = None
    drawn: list[Decoy] = []

    for kind in _KINDS:
        ordinal = 0
        while (left := partial.slots_left(kind)) > 0:
            # The mix never reads the cell: the draw is the task seed's,
            # per kind and decoy, among the entries whose slots still fit.
            stream = fork_stream(task_seed, "decoy mix", kind.value, ordinal)
            ordinal += 1
            entry = _drawn(pack.decoy_mix, kind, left, stream)
            # With nothing to draw, every slot left of the kind stays empty.
            if entry is None:
                for _ in range(left):
                    partial.leave_empty(kind)
                break

            far = far or _far(partial, base, pack, target, numbers.decoy_radius)
            placed = _place_decoy(
                partial,
                base,
                pack,
                far,
                entry,
                held,
                numbers,
                attempt_seed,
                recorder,
            )
            # A decoy never fails its target: its slot is left empty.
            if not placed:
                partial.leave_empty(kind)
            drawn.append(Decoy(entry, kind, placed))

    return tuple(drawn)


def _drawn(
    mix: Mapping[DecoyEntry, float],
    kind: SlotKind,
    left: int,
    stream: random.Random,
) -> DecoyEntry | None:
    """An entry of the kind drawn by weight among those that fit; or None."""

    fitting = [
        (entry, weight)
        for entry, weight in mix.items()
        if weight > 0 and _kind(entry) is kind and _slots_taken(entry) <= left
    ]
    if not fitting:
        return None

    return stream.choices(
        [entry for entry, _ in fitting],
        weights=[weight for _, weight in fitting],
    )[0]


def _kind(entry: DecoyEntry) -> SlotKind:
    """The kind of slot the entry's first command fills."""

    if isinstance(entry, SingleInit):
        return SlotKind.INIT

    return _RECIPES[entry].steps[0].slot


def _slots_taken(entry: DecoyEntry) -> int:
    """How many slots of its kind the entry's own steps fill, tails aside."""

    if isinstance(entry, SingleInit):
        return 1

    return len(_RECIPES[entry].steps)


def _place_decoy(
    partial: PartialMergedLog,
    base: Log,
    pack: LoadedPack,
    far: _Far,
    entry: DecoyEntry,
    held: frozenset[ValueClass],
    numbers: ChallengeNumbers,
    attempt_seed: int,
    recorder: Recorder,
) -> bool:
    """The entry kept on one of its far bindings; False if none took it."""

    kind = _kind(entry)
    failed: list[DecoyFailure] = []
    # Each binding replaces one that failed, so none is drawn twice.
    tried: set[Candidate] = set()

    for attempt in range(numbers.decoy_bindings):
        # Each binding draws anew, keyed by the slot it would fill.
        slot = partial.next_slot(kind)
        seed = fork_seed(attempt_seed, "decoy", slot.kind.value, slot.index)
        seed = seed if attempt == 0 else fork_seed(seed, "binding", attempt)
        stream = fork_stream(seed, "far binding")

        trial = partial.trial()
        outcome = _placed_on_far_binding(
            trial,
            base,
            pack,
            far,
            entry,
            held,
            numbers,
            seed,
            recorder,
            stream,
            tried,
        )
        if outcome is None:
            outcome = _why_not_far(trial, partial, pack, far)
        if outcome is not None:
            if outcome is DecoyFailure.ANCHOR_TOO_CLOSE:
                recorder.placement_refused(PlacementRefusal.ANCHOR_TOO_CLOSE)
            failed.append(outcome)
            continue

        partial.adopt(trial, entry)
        retried(recorder, Level.BINDING, failed, placed=True)
        return True

    retried(recorder, Level.BINDING, failed, placed=False)

    return False


def _placed_on_far_binding(
    trial: PartialMergedLog,
    base: Log,
    pack: LoadedPack,
    far: _Far,
    entry: DecoyEntry,
    held: frozenset[ValueClass],
    numbers: ChallengeNumbers,
    seed: int,
    recorder: Recorder,
    stream: random.Random,
    tried: set[Candidate],
) -> DecoyFailure | None:
    """The entry placed on the trial on a far binding drawn; why not, if not."""

    # `tried` holds the bindings drawn before, which this adds its own to.

    if isinstance(entry, SingleInit):
        return _placed_alone(trial, base, pack, far, entry, seed, recorder)

    binding = _drawn_binding(far, pack, entry, stream, tried)
    if binding is None:
        return DecoyFailure.NO_FAR_BINDING
    tried.add(binding)

    if entry in (RecipeName.TOP_UP, RecipeName.LURE_UPDATE):
        pair = top_up_pair(trial, base, binding)
        # `Fresh`: no earlier version on the pair, injected ones included;
        # a lure's update is also `Off` the held pair's values.
        avoided = _values(trial, pack, binding)
        if entry is RecipeName.LURE_UPDATE:
            avoided |= held
        value = place_extension(
            trial,
            base,
            pack,
            pair,
            avoided,
            trial.next_slot(SlotKind.UPDATE),
            seed,
            recorder,
        )
        return DecoyFailure.UNPLACED if value is None else None

    end = place_decoy_lure(
        trial, base, pack, binding, entry, held, numbers, seed, recorder, 0
    )

    return DecoyFailure.UNPLACED if end is None else None


def _drawn_binding(
    far: _Far,
    pack: LoadedPack,
    recipe: RecipeName,
    stream: random.Random,
    tried: set[Candidate],
) -> Candidate | None:
    """A far entity drawn uniformly, then the recipe's pair on it; or None."""

    fitting = [
        binding
        for binding in far.bindings
        if binding not in tried and _fits(pack, recipe, binding)
    ]
    entities = list(dict.fromkeys(binding.named for binding in fitting))
    if not entities:
        return None

    entity = stream.choice(entities)

    return stream.choice(
        [binding for binding in fitting if binding.named == entity]
    )


def _fits(pack: LoadedPack, recipe: RecipeName, binding: Candidate) -> bool:
    """Whether the recipe's decoy form may take the binding."""

    holder = binding.holder
    # Every recipe is filled for a pair a question may ask.
    if not holder.askable:
        return False

    # A MUTATE moving a pair on, at hops 0, where the entity holds it.
    if recipe in (RecipeName.TOP_UP, RecipeName.LURE_UPDATE):
        return not binding.path and holder.writable

    # A lookalike of the named entity, so of a nameable type, made by the
    # recipe at its hops wherever the pack enables it for the binding type.
    hops = 0 if recipe is RecipeName.LURE else 1

    return (
        len(binding.path) == hops
        and binding.nameable
        and not binding.forks
        and (recipe, binding.binding_type) in pack.enabled_recipes
    )


def _placed_alone(
    trial: PartialMergedLog,
    base: Log,
    pack: LoadedPack,
    far: _Far,
    entry: SingleInit,
    seed: int,
    recorder: Recorder,
) -> DecoyFailure | None:
    """The INIT kept on the trial as an intent running it alone does."""

    slot = trial.next_slot(SlotKind.INIT)
    streams = Streams(seed, slot, pack)

    # The intent mirrored is drawn first: its roles say what the INIT links
    # to, each a far entity of the role's type drawn uniformly.
    intent = streams.mirror.choice(alone(pack, entry.action_type))
    step = intent.steps[0]
    assert isinstance(step, LoadedInitStep)

    bound: dict[str, NodeId] = {}
    paths = Paths(_graph(trial, pack))
    for role in dict.fromkeys(step.links.values()):
        wanted = intent.roles[role].entity_type
        of_type = [
            entity
            for entity in far.entities
            if wanted is None or paths.type_of(entity) == wanted
        ]
        if not of_type:
            return DecoyFailure.NO_FAR_BINDING
        bound[role] = streams.holders.choice(of_type)

    kept, refused = _first_point(
        trial, base, pack, (intent.name, step), bound, slot, streams
    )
    for reason in refused:
        recorder.placement_refused(reason)
    # Each try is either refused or kept, so a binding with no refusal
    # reached no check.
    if not kept and not refused:
        recorder.placement_refused(PlacementRefusal.NO_LEGAL_SESSION)
    retried(recorder, Level.SESSION, refused, placed=kept)

    return None if kept else DecoyFailure.UNPLACED


def _first_point(
    trial: PartialMergedLog,
    base: Log,
    pack: LoadedPack,
    mirrored: tuple[str, LoadedInitStep],
    bound: Mapping[str, NodeId],
    slot: Slot,
    streams: Streams,
) -> tuple[bool, list[PlacementRefusal]]:
    """Whether the INIT was kept at the first point taking it, and refusals."""

    # `mirrored` is the intent run alone, and its first step, the INIT.
    intent, step = mirrored
    refused: list[PlacementRefusal] = []
    entity_type = pack.action_types[step.action_type].referent_type
    # An INIT needs only what it links to live, so any session the base
    # has will do, and any boundary in it.
    sessions = sorted(boundaries(base, pack))

    for point in shuffled_points(base, pack, sessions, streams.sampler):
        run = trial.dry_run()
        registry = run.registry_at(point)
        avoid = held_later_per_relation(
            run.after(point), registry, pack, entity_type
        )
        command = InitCommand(
            point.session,
            step.initiator,
            step.action_type,
            writes={},
            source=step.source,
            links={link: bound[role] for link, role in step.links.items()},
            filters=step.filters,
        )
        filled = streams.factory.fill(command, registry, avoid)
        if filled is FillRefusal.EXCLUSION_LIST_EMPTY:
            refused.append(PlacementRefusal.EXCLUSION_LIST_EMPTY)
            continue
        if isinstance(filled, FillRefusal):
            continue
        if isinstance(filled, Refusal):
            refused.append(refused_by_predicate(filled).reason)
            continue

        # The first step of its intent, so it has no window and no ETA.
        outcome = run.step(
            point,
            slot,
            filled,
            IntentStep(intent, 0, run.instance),
        )
        if isinstance(outcome, Refused):
            refused.append(outcome.reason)
            continue

        trial.keep(run)
        return True, refused

    return False, refused


def _why_not_far(
    trial: PartialMergedLog,
    partial: PartialMergedLog,
    pack: LoadedPack,
    far: _Far,
) -> DecoyFailure | None:
    """Why the decoy the trial added isn't far; None if it is."""

    kept = len(partial.placed().injections)
    placed = trial.placed()
    added = placed.injections[kept:]
    made = _made(added)

    # It touches no entity within a hop of a path: none it acts on or links
    # to, besides those it made itself.
    if not _touched(added).isdisjoint(far.near_paths - made):
        return DecoyFailure.NEAR_A_PATH

    log = placed.merged.log
    by_type = anchors(log, fold_trace(log.records, pack), pack)
    for entity_type, of_type in by_type.items():
        close = far.path_anchors.get(entity_type, ())
        for entity in made & of_type.keys():
            if not _far_from(of_type[entity], close):
                return DecoyFailure.ANCHOR_TOO_CLOSE

    return None


def _far(
    partial: PartialMergedLog,
    base: Log,
    pack: LoadedPack,
    target: Candidate,
    radius: int,
) -> _Far:
    """The entities and anchors decoys keep away from, and the far ones."""

    placed = partial.placed()
    log = placed.merged.log
    graph = fold_trace(log.records, pack)
    lookalikes = noisy_lookalikes(
        target, log, graph, pack, _made(placed.injections)
    )
    # Every lookalike's path, a lure's or not: a decoy on one could make it
    # a lure, or fork its hop.
    on_paths = {target.named, target.holder.entity} | {
        entity
        for lookalike in lookalikes
        for entity in (lookalike.entity, lookalike.end)
        if entity is not None
    }
    near_paths = _within(graph, on_paths, radius)

    by_type = anchors(log, graph, pack)
    path_anchors = {
        entity_type: tuple(of_type[e] for e in on_paths if e in of_type)
        for entity_type, of_type in by_type.items()
    }

    # The backbone's, by creation: the base's order is fixed before any draw.
    paths = Paths(graph)
    entities = tuple(
        entity
        for record in base.records
        if isinstance(record, InitEvent)
        and (entity := record.new_id) not in near_paths
        and _far_from(
            by_type.get(paths.type_of(entity), {}).get(entity, {}),
            path_anchors.get(paths.type_of(entity), ()),
        )
    )
    g_base = fold_trace(base.records, pack)
    far_entities = frozenset(entities)
    bindings = tuple(
        binding
        for hops in (0, 1)
        for binding in candidates(base, g_base, pack, hops)
        if binding.named in far_entities
    )

    return _Far(near_paths, path_anchors, entities, bindings)


def _far_from(anchor: AnchorValues, close: Sequence[AnchorValues]) -> bool:
    """Whether the anchor is in no near or same zone of any close one."""

    # An entity with no anchor names nothing a question could confuse.
    return not anchor or not any(
        in_near_zone(anchor, theirs) or in_same_zone(anchor, theirs)
        for theirs in close
    )


def _within(
    graph: Graph, entities: Iterable[NodeId], radius: int
) -> frozenset[NodeId]:
    """The entities, and every one within the radius of links, either way."""

    found = set(entities)
    links = graph.links().items()

    for _ in range(radius):
        reached = {
            other
            for (source, _), target in links
            for one, other in ((source, target), (target, source))
            if one in found
        }
        if reached <= found:
            break
        found |= reached

    return frozenset(found)


def _touched(injections: Sequence[Injection]) -> frozenset[NodeId]:
    """Every entity the injections act on, link to, or make."""

    found: set[NodeId] = set()

    for injection in injections:
        for record in injection.accepted.records:
            if isinstance(record, InitEvent):
                found.add(record.new_id)
                found.update(record.links.values())
            elif isinstance(record, MutateEvent):
                found.add(record.referent)

    return frozenset(found)


def _made(injections: Sequence[Injection]) -> frozenset[NodeId]:
    """Every entity the injections made."""

    return frozenset(
        record.new_id
        for injection in injections
        for record in injection.accepted.records
        if isinstance(record, InitEvent)
    )


def _values(
    trial: PartialMergedLog, pack: LoadedPack, binding: Candidate
) -> frozenset[ValueClass]:
    """Every value the binding's pair holds on the trial so far."""

    holder = binding.holder
    chain = _graph(trial, pack).update_chain((holder.entity, holder.relation))

    return frozenset(node.value for node in chain)


def _graph(trial: PartialMergedLog, pack: LoadedPack) -> Graph:
    """The trial's merged log so far, folded."""

    return fold_trace(trial.placed().merged.log.records, pack)
