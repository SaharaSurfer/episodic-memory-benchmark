import functools
import random
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Never

from mbench.challenge._anchors import AnchorValues
from mbench.challenge._avoid import held_later_per_relation
from mbench.challenge._backbone import Backbone
from mbench.challenge._conflict import place_conflict
from mbench.challenge._extensions import place_extension, top_up_pair
from mbench.challenge._far import far_from, on_paths, too_close
from mbench.challenge._ladder import (
    CLIMBED,
    Kept,
    Skipped,
    alternatives,
    fall_back,
)
from mbench.challenge._lures import place_decoy_lure
from mbench.challenge._merge import Injection, Slot, SlotKind, SlotPoint, made
from mbench.challenge._partial_log import DryRun, PartialMergedLog, Refused
from mbench.challenge._paths import Paths
from mbench.challenge._placed import ConflictStep, Decoy
from mbench.challenge._recipes import (
    AGREEING_DECOY,
    CONFLICT,
    LURE,
    LURE_FAR_HOLDER,
    LURE_FRESH_HOLDER,
    LURE_UPDATE,
    TOP_UP,
    Recipe,
)
from mbench.challenge._recorder import Recorder
from mbench.challenge._refusals import DecoyFailure, PlacementRefusal
from mbench.challenge._session_level import (
    SessionLevel,
    Tried,
    init_command,
    shuffled_points,
    triaged,
)
from mbench.challenge._streams import Streams
from mbench.challenge._targets import Candidate
from mbench.config import ChallengeNumbers
from mbench.core.folds.graph import Graph
from mbench.core.recipes import RecipeName
from mbench.core.records.commands import InitCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import (
    InitEvent,
    IntentStep,
    MutateEvent,
)
from mbench.core.records.seeds import fork_seed, fork_stream
from mbench.core.regeneration_log import Level
from mbench.core.values.protocol import ValueClass
from mbench.packs.decoys import alone
from mbench.packs.spec import (
    DecoyEntry,
    LoadedInitStep,
    LoadedPack,
    SingleInit,
)

# The recipes whose decoy forms fill slots, by name.
_RECIPES: Mapping[RecipeName, Recipe] = {
    recipe.name: recipe
    for recipe in (
        TOP_UP,
        CONFLICT,
        LURE,
        LURE_FAR_HOLDER,
        LURE_FRESH_HOLDER,
        LURE_UPDATE,
        AGREEING_DECOY,
    )
}

# Least flexible first: an INIT's forced tail may take update slots, which
# the update decoys then leave it. A double disclosure comes last: a
# conflict seals its pair, or its entity, which no later decoy could touch.
_KINDS = (SlotKind.INIT, SlotKind.UPDATE, SlotKind.DOUBLE_DISCLOSURE)

# Per step of a decoy conflict's fallbacks, the entry its slot is placed for.
_FALLBACKS = (
    (ConflictStep.ASKED_RELATION, RecipeName.CONFLICT),
    (ConflictStep.ANY_FAR_PAIR, RecipeName.CONFLICT),
    (ConflictStep.AGREEING, RecipeName.AGREEING_DECOY),
)

# Whether a far binding may take a decoy.
type Fits = Callable[[Candidate], bool]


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
    backbone: Backbone,
    target: Candidate,
    held: frozenset[ValueClass],
    numbers: ChallengeNumbers,
    task_seed: int,
    recorder: Recorder,
) -> tuple[Decoy, ...]:
    """Every decoy drawn, each taking its slots or leaving one empty."""

    # `held` is every value the held pair holds, which `Off` keeps a decoy
    # off as it keeps a lure. The entry a decoy draws comes
    # from the task seed, so it says nothing of how often the cell failed;
    # where it goes, from the attempt's, as every placement. What decoys
    # keep away from is read once, at the first draw: a decoy touches no
    # path, so it changes none, and a pack with no mix needs none of it.
    pack = partial.pack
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

            far = far or _far(partial, backbone, target, numbers.decoy_radius)
            placing = _Placing(far, held, numbers)
            step: ConflictStep | None = None
            if entry is RecipeName.CONFLICT:
                step = _place_decoy_conflict(partial, placing, target, recorder)
                placed = step is not None
            else:
                placed = _place_decoy(
                    partial, placing, entry, _fitting(pack, entry), recorder
                )
            # A decoy never fails its target: its slot is left empty.
            if not placed:
                partial.leave_empty(kind)
            drawn.append(Decoy(entry, kind, placed, step))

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


@dataclass(frozen=True)
class _Placing:
    """What every decoy of one placement is placed with."""

    far: _Far
    # Every value the held pair holds, which `Off` keeps a decoy off.
    held: frozenset[ValueClass]
    numbers: ChallengeNumbers


def _place_decoy_conflict(
    partial: PartialMergedLog,
    placing: _Placing,
    target: Candidate,
    recorder: Recorder,
) -> ConflictStep | None:
    """The conflict's decoy form kept down its fallbacks: the step; or None."""

    # The asked type on the asked relation first, so a conflict there says
    # nothing of the entity asked; then any far pair a conflict may take;
    # then, so the slots still sum to A, an agreeing double disclosure.
    # Each step tries the config's far bindings; a conflict's second step
    # none its first tried, while a pair no conflict took may still agree.
    holder = target.holder
    asked = (holder.type, holder.relation)
    pack = partial.pack
    fits: Mapping[ConflictStep, Fits] = {
        ConflictStep.ASKED_RELATION: lambda binding: (
            _contestable(binding)
            and (binding.holder.type, binding.holder.relation) == asked
        ),
        ConflictStep.ANY_FAR_PAIR: _contestable,
        ConflictStep.AGREEING: _fitting(pack, RecipeName.AGREEING_DECOY),
    }
    # Per entry, the bindings its steps tried.
    tried: dict[DecoyEntry, set[Candidate]] = defaultdict(set)

    def placed_at(step: ConflictStep, entry: DecoyEntry) -> ConflictStep | None:
        """The step, if the entry was kept on one of its far bindings."""

        kept = _place_decoy(
            partial, placing, entry, fits[step], recorder, tried[entry], step
        )

        return step if kept else None

    for step, entry in _FALLBACKS:
        attempt = functools.partial(placed_at, step, entry)
        # The first step is no fallback: only each after it records one.
        fell_back = CLIMBED.get(step)
        kept = (
            attempt()
            if fell_back is None
            else fall_back(recorder, Level.BINDING, fell_back, attempt)
        )
        if kept is not None:
            return kept

    return None


def _contestable(binding: Candidate) -> bool:
    """Whether a conflict may take the binding: a pair that isn't once."""

    # A conflict is never on a once relation: no MUTATE writes it.
    # Any such far pair, asked or not: a double disclosure is haystack.
    return not binding.path and binding.holder.writable


def _agreeable(pack: LoadedPack, binding: Candidate) -> bool:
    """Whether an agreeing double disclosure may take the binding."""

    holder = binding.holder

    # It names the fresh value it writes, which a status action fixes, so
    # it is never on a status; its MUTATE is injected like a top-up.
    return (
        _contestable(binding)
        and holder.extendable
        and holder.relation != pack.entity_types[holder.type].status
    )


def _place_decoy(
    partial: PartialMergedLog,
    placing: _Placing,
    entry: DecoyEntry,
    fits: Fits,
    recorder: Recorder,
    tried: set[Candidate] | None = None,
    step: ConflictStep | None = None,
) -> bool:
    """The entry kept on one of its far bindings; False if none took it."""

    # `tried` holds the bindings tried before, which a fallback step shares
    # with the steps after it; each step's draws are its own.
    kind = _kind(entry)
    # Each binding replaces one that failed, so none is drawn twice.
    tried = set() if tried is None else tried

    def on_binding(attempt: int) -> PartialMergedLog | DecoyFailure:
        """The entry tried on a trial of its own: the trial, or why not."""

        # Each binding draws anew, keyed by the slot it would fill: its
        # streams are its own, not the log's for the slot.
        slot = partial.next_slot(kind)
        seed = fork_seed(
            partial.attempt_seed, "decoy", slot.kind.value, slot.index
        )
        seed = seed if step is None else fork_seed(seed, "ladder", step.value)
        seed = seed if attempt == 0 else fork_seed(seed, "binding", attempt)
        stream = fork_stream(seed, "far binding")
        streams = Streams(seed, slot, partial.pack)

        trial = partial.trial()
        # A single INIT binds its roles itself, so it draws no binding.
        binding = (
            None
            if isinstance(entry, SingleInit)
            else _drawn_binding(placing.far, fits, stream, tried)
        )
        if binding is None and not isinstance(entry, SingleInit):
            return DecoyFailure.NO_FAR_BINDING
        if binding is not None:
            tried.add(binding)
        outcome = _placed_on_far_binding(
            trial, placing, entry, binding, (slot, streams), recorder
        )
        if outcome is None:
            outcome = _why_not_far(trial, partial, placing.far)
        if outcome is DecoyFailure.ANCHOR_TOO_CLOSE:
            recorder.placement_refused(PlacementRefusal.ANCHOR_TOO_CLOSE)

        return trial if outcome is None else outcome

    # Out of bindings, the decoy leaves its slot empty: its caller's exit,
    # not a level climbed.
    kept = alternatives(
        recorder,
        Level.BINDING,
        (
            functools.partial(on_binding, attempt)
            for attempt in range(placing.numbers.decoy_bindings)
        ),
    )
    if kept is None:
        return False

    partial.adopt(kept, entry)

    return True


def _placed_on_far_binding(
    trial: PartialMergedLog,
    placing: _Placing,
    entry: DecoyEntry,
    binding: Candidate | None,
    drawing: tuple[Slot, Streams],
    recorder: Recorder,
) -> DecoyFailure | None:
    """The entry placed on the trial on the far binding; why not, if not."""

    # `drawing` is the slot the entry's first step fills, and the binding's
    # streams for it.
    slot, streams = drawing
    held = placing.held

    if isinstance(entry, SingleInit):
        return _placed_alone(trial, placing.far, entry, drawing, recorder)
    assert binding is not None
    pair = (binding.holder.entity, binding.holder.relation)

    if entry is RecipeName.CONFLICT:
        # `Fresh`: both values off every earlier version on the pair.
        contested = place_conflict(
            trial,
            binding,
            trial.values_on(pair),
            slot,
            recorder,
            streams=streams,
        )
        return DecoyFailure.DECOY_UNPLACED if contested is None else None

    if entry is RecipeName.AGREEING_DECOY:
        # Any two sources the pack declares, whatever their authority: the
        # one value they both state already says it is no conflict.
        value = place_extension(
            trial,
            top_up_pair(trial, binding),
            trial.values_on(pair),
            slot,
            recorder,
            streams=streams,
            agreeing=_two_sources(trial.pack),
        )
        return DecoyFailure.DECOY_UNPLACED if value is None else None

    if entry in (RecipeName.TOP_UP, RecipeName.LURE_UPDATE):
        # `Fresh`: no earlier version on the pair, injected ones included;
        # a lure's update is also `Off` the held pair's values.
        avoided = trial.values_on(pair)
        if entry is RecipeName.LURE_UPDATE:
            avoided |= held
        value = place_extension(
            trial,
            top_up_pair(trial, binding),
            avoided,
            slot,
            recorder,
            streams=streams,
        )
        return DecoyFailure.DECOY_UNPLACED if value is None else None

    end = place_decoy_lure(
        trial, binding, entry, held, placing.numbers, streams, recorder
    )

    return DecoyFailure.DECOY_UNPLACED if end is None else None


def _two_sources(pack: LoadedPack) -> list[tuple[str, str]]:
    """Every ordered pair of two sources the pack declares, in a fixed order."""

    return [
        (first, second)
        for first in pack.sources
        for second in pack.sources
        if first != second
    ]


def _drawn_binding(
    far: _Far,
    fits: Fits,
    stream: random.Random,
    tried: set[Candidate],
) -> Candidate | None:
    """A far entity drawn uniformly, then a pair on it that fits; or None."""

    fitting = [
        binding
        for binding in far.bindings
        if binding not in tried and fits(binding)
    ]
    entities = list(dict.fromkeys(binding.named for binding in fitting))
    if not entities:
        return None

    entity = stream.choice(entities)

    return stream.choice(
        [binding for binding in fitting if binding.named == entity]
    )


def _fitting(pack: LoadedPack, entry: DecoyEntry) -> Fits:
    """The test of a far binding the entry's decoy may take."""

    if isinstance(entry, SingleInit):
        return lambda _: False
    if entry is RecipeName.AGREEING_DECOY:
        return lambda binding: _agreeable(pack, binding)

    return lambda binding: _fits(pack, entry, binding)


def _fits(pack: LoadedPack, recipe: RecipeName, binding: Candidate) -> bool:
    """Whether the recipe's decoy form may take the binding."""

    holder = binding.holder
    # Every recipe is filled for a pair a question may ask.
    if not holder.askable:
        return False

    # A MUTATE moving a pair on, at hops 0, where the entity holds it.
    if recipe in (RecipeName.TOP_UP, RecipeName.LURE_UPDATE):
        return not binding.path and holder.extendable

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
    far: _Far,
    entry: SingleInit,
    drawing: tuple[Slot, Streams],
    recorder: Recorder,
) -> DecoyFailure | None:
    """The INIT kept on the trial as an intent running it alone does."""

    slot, streams = drawing
    pack = trial.pack

    # The intent mirrored is drawn first: its roles say what the INIT links
    # to, each a far entity of the role's type drawn uniformly.
    intent = streams.mirror.choice(alone(pack, entry.action_type))
    step = intent.steps[0]
    assert isinstance(step, LoadedInitStep)

    bound: dict[str, NodeId] = {}
    paths = Paths(trial.graph())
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

    # An INIT needs only what it links to live, so any session the base
    # has will do, and any boundary in it.
    groups = trial.boundaries
    level = SessionLevel()
    kept = level.walk(
        shuffled_points(groups, sorted(groups), streams.sampler),
        trial.dry_run,
        lambda point, run: _tried(
            pack, (intent.name, step), bound, slot, streams, point, run
        ),
    )
    if isinstance(kept, Kept):
        trial.keep(kept.run)
    level.settle(recorder, kept)

    return None if isinstance(kept, Kept) else DecoyFailure.DECOY_UNPLACED


def _tried(
    pack: LoadedPack,
    mirrored: tuple[str, LoadedInitStep],
    bound: Mapping[str, NodeId],
    slot: Slot,
    streams: Streams,
    point: SlotPoint,
    run: DryRun,
) -> Tried[None, Never]:
    """The INIT tried at the point, on the run opened for it."""

    # `mirrored` is the intent run alone, and its first step, the INIT.
    intent, step = mirrored
    entity_type = pack.action_types[step.action_type].referent_type

    registry = run.registry_at(point)
    avoid = held_later_per_relation(
        run.after(point), registry, pack, entity_type
    )
    filled = triaged(
        streams.factory.fill(init_command(step, point, bound), registry, avoid)
    )
    if isinstance(filled, Refused | Skipped):
        return filled
    assert isinstance(filled, InitCommand)

    # The first step of its intent, so it has no window and no ETA.
    outcome = run.step(point, slot, filled, IntentStep(intent, 0, run.instance))
    if isinstance(outcome, Refused):
        return outcome

    return Kept(run, None)


def _why_not_far(
    trial: PartialMergedLog, partial: PartialMergedLog, far: _Far
) -> DecoyFailure | None:
    """Why the decoy the trial added isn't far; None if it is."""

    kept = len(partial.placed().injections)
    placed = trial.placed()
    added = placed.injections[kept:]
    its_own = made(added)

    # It touches no entity within a hop of a path: none it acts on or links
    # to, besides those it made itself.
    if not _touched(added).isdisjoint(far.near_paths - its_own):
        return DecoyFailure.NEAR_A_PATH

    if too_close(trial.anchors(), its_own, far.path_anchors):
        return DecoyFailure.ANCHOR_TOO_CLOSE

    return None


def _far(
    partial: PartialMergedLog,
    backbone: Backbone,
    target: Candidate,
    radius: int,
) -> _Far:
    """The entities and anchors decoys keep away from, and the far ones."""

    graph = partial.graph()
    # A decoy on a path could also make its lookalike a lure, or fork its
    # hop.
    lookalike_paths = on_paths(target, partial)
    near_paths = _within(graph, lookalike_paths.entities, radius)
    path_anchors = lookalike_paths.anchors

    by_type = partial.anchors()

    # The backbone's, by creation: the base's order is fixed before any draw.
    paths = Paths(graph)
    entities = tuple(
        entity
        for record in backbone.log.records
        if isinstance(record, InitEvent)
        and (entity := record.new_id) not in near_paths
        and far_from(
            by_type.get(paths.type_of(entity), {}).get(entity, {}),
            path_anchors.get(paths.type_of(entity), ()),
        )
    )
    far_entities = frozenset(entities)
    # The backbone lists each hops once, for every attempt.
    bindings = tuple(
        binding
        for hops in (0, 1)
        for binding in backbone.listed(hops)
        if binding.named in far_entities
    )

    return _Far(near_paths, path_anchors, entities, bindings)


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
