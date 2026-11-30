import random
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from enum import Enum, auto

from mbench.challenge._avoid import held_later, held_later_per_relation
from mbench.challenge._merge import SlotKind, SlotPoint
from mbench.challenge._partial_log import DryRun, Refused, refused_by_predicate
from mbench.challenge._refusals import PlacementRefusal
from mbench.core.legality.predicate import Refusal
from mbench.core.records.commands import InitCommand, MutateCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import InitEvent, IntentStep
from mbench.core.records.seeds import fork_seed, fork_stream
from mbench.core.values.factory import Factory, FillRefusal
from mbench.core.values.protocol import ValueClass
from mbench.packs.spec import (
    LoadedDisclosureStep,
    LoadedInitStep,
    LoadedIntent,
    LoadedIntentStep,
    LoadedMutateStep,
    LoadedOneOf,
    LoadedPack,
    LoadedStep,
    MutateAction,
)


class SlotsShort(Enum):
    """A tail drawn that needs a slot of a kind the budget has none left of."""

    SLOTS_SHORT = auto()


class _Unfilled(Enum):
    """A step the factory found no values for, which no check saw."""

    UNFILLED = auto()


@dataclass(frozen=True)
class Unplaced:
    """A tail step no slot point took, and why each point refused it."""

    refused: tuple[PlacementRefusal, ...]


@dataclass(frozen=True)
class Off:
    """A pair the tail keeps off some values: the lure's end pair."""

    # The role of the entity holding the pair, made by the recipe.
    role: str
    relation: str
    values: frozenset[ValueClass]


@dataclass(frozen=True)
class Tailed:
    """A run with a forced tail placed, and the entity made for each role."""

    run: DryRun
    roles: Mapping[str, NodeId]


def carriable(
    intent: LoadedIntent, bound: frozenset[str] = frozenset()
) -> bool:
    """Whether a lure mirroring the intent's first step can carry its tail."""

    # `bound` holds the roles bound to existing entities: a far holder's.
    # The roles the recipe makes: the lure, then what the tail creates.
    first = intent.steps[0]
    assert isinstance(first, LoadedInitStep)
    made = {first.creates, *bound}

    # A tail step on a role the arc binds up front would need a binding the
    # lure has none of, and a READ fills no slot.
    for group in tail_groups(intent):
        for number in intent.step_groups[group]:
            created: set[str] = set()
            for steps in _branches(intent.steps[number]):
                known = set(made)
                for step in steps:
                    if isinstance(step, LoadedDisclosureStep):
                        return False
                    if any(role not in known for role in step.uses):
                        return False
                    if isinstance(step, LoadedInitStep):
                        known.add(step.creates)
                created |= known
            made |= created

    return True


def tail_groups(intent: LoadedIntent) -> tuple[int, ...]:
    """The step groups an arc's first group forces, up to its first option."""

    if len(intent.step_groups) == 1:
        return ()

    return intent.forced_tail(1)


def place_tail(
    run: DryRun,
    pack: LoadedPack,
    intent: LoadedIntent,
    groups: Mapping[int, tuple[int, ...]],
    made: tuple[SlotPoint, NodeId],
    off: Off,
    stream: random.Random,
    anchors: Mapping[str, Mapping[str, ValueClass]],
    bound: Mapping[str, NodeId] | None = None,
) -> Tailed | SlotsShort | Unplaced:
    """The run with the forced tail of the INIT it holds placed after it."""

    # `groups` holds the base's boundaries per session; `made` the INIT's
    # point and the entity it made, whose role the tail's steps use;
    # `anchors` the values given, per role, to the INIT making it; `bound`
    # the existing entity per role the INIT links to.
    point, entity = made
    first = intent.steps[0]
    assert isinstance(first, LoadedInitStep)
    roles = {**(bound or {}), first.creates: entity}
    # Sessions are numbered from 1, so the highest is the scenario's length.
    last = max(groups, default=0)
    previous = point.session

    for group in tail_groups(intent):
        window = intent.steps[intent.first_step(group)].window
        assert window is not None
        sessions = [
            session
            for session in range(
                window.first_session(previous),
                window.last_session(previous) + 1,
            )
            if session <= last
        ]
        refused: list[PlacementRefusal] = []
        placed: tuple[DryRun, dict[str, NodeId], SlotPoint] | None = None

        for at in _points(groups, sessions, stream):
            # Each point on its own copy, so a refused one leaves nothing.
            outcome = _run_group(
                _Tried(
                    run.fork(),
                    pack,
                    intent,
                    group,
                    at,
                    dict(roles),
                    off,
                    anchors,
                ),
                stream.getrandbits(64),
            )
            if isinstance(outcome, SlotsShort):
                return outcome
            if isinstance(outcome, Refused):
                refused.append(outcome.reason)
                continue
            if isinstance(outcome, _Unfilled):
                continue
            placed = (*outcome, at)
            break

        if placed is None:
            # A window wholly past the last session leaves the arc undone, as
            # the backbone leaves one pending; a step refused in range fails.
            if not sessions:
                return Tailed(run, roles)
            return Unplaced(tuple(refused))
        run, roles, at = placed
        previous = at.session

    return Tailed(run, roles)


@dataclass(frozen=True)
class _Tried:
    """One tail step group tried at a slot point, on its own run."""

    run: DryRun
    pack: LoadedPack
    intent: LoadedIntent
    group: int
    point: SlotPoint
    # Per role, the entity the recipe made for it so far.
    roles: dict[str, NodeId]
    off: Off
    # Per role, the values given to the INIT making it.
    anchors: Mapping[str, Mapping[str, ValueClass]]


def _run_group(
    tried: _Tried, seed: int
) -> tuple[DryRun, dict[str, NodeId]] | SlotsShort | Refused | _Unfilled:
    """The group's steps run at the point, and the roles they made."""

    run, roles = tried.run, tried.roles

    for number in tried.intent.step_groups[tried.group]:
        step = tried.intent.steps[number]
        factory = Factory(fork_seed(seed, number), tried.pack)

        if isinstance(step, LoadedOneOf):
            drawn = _draw(tried, step, number, run, roles, seed)
            if not isinstance(drawn, tuple):
                return drawn
            run, roles = drawn
        else:
            outcome = _run_steps(tried, (step,), number, run, roles, factory)
            if outcome is not None:
                return outcome

        # Checked only once a `one_of` is drawn, so a tight budget doesn't
        # favour the alternative that fits.
        if not run.fits_slots():
            return SlotsShort.SLOTS_SHORT

    return run, roles


def _draw(
    tried: _Tried,
    step: LoadedOneOf,
    number: int,
    run: DryRun,
    roles: dict[str, NodeId],
    seed: int,
) -> tuple[DryRun, dict[str, NodeId]] | Refused | _Unfilled:
    """One alternative, drawn by weight among those whose dry run passes."""

    passing: list[tuple[int, DryRun, dict[str, NodeId]]] = []
    refused: list[Refused] = []

    for index, alternative in enumerate(step.alternatives):
        # Each on its own copy and stream, as the backbone's draw.
        branch, branch_roles = run.fork(), dict(roles)
        factory = Factory(fork_seed(seed, number, index), tried.pack)
        outcome = _run_steps(
            tried, alternative.steps, number, branch, branch_roles, factory
        )
        if isinstance(outcome, Refused):
            refused.append(outcome)
        elif outcome is None:
            passing.append((alternative.weight, branch, branch_roles))

    # With none passing, a check's refusal says more than a failed fill.
    if not passing:
        return refused[0] if refused else _Unfilled.UNFILLED

    stream = fork_stream(seed, "one_of", number)
    _, drawn, drawn_roles = stream.choices(
        passing, weights=[weight for weight, _, _ in passing]
    )[0]

    return drawn, drawn_roles


def _run_steps(
    tried: _Tried,
    steps: tuple[LoadedStep, ...],
    number: int,
    run: DryRun,
    roles: dict[str, NodeId],
    factory: Factory,
) -> Refused | _Unfilled | None:
    """Run the steps in order on the run: None if each passed or skipped."""

    for step in steps:
        # `carriable` leaves only event steps in a tail a lure mirrors.
        assert not isinstance(step, LoadedDisclosureStep)
        # A role made only by an alternative not drawn leaves the step
        # unrun, as the backbone skips it.
        if any(role not in roles for role in step.uses):
            continue

        outcome = _run_step(tried, step, number, run, roles, factory)
        if outcome is not None:
            return outcome

    return None


def _run_step(
    tried: _Tried,
    step: LoadedInitStep | LoadedMutateStep,
    number: int,
    run: DryRun,
    roles: dict[str, NodeId],
    factory: Factory,
) -> Refused | _Unfilled | None:
    """Run one step on the run, its values drawn: None if it is accepted."""

    point, pack = tried.point, tried.pack
    registry = run.registry_at(point)
    later = run.after(point)

    off = tried.off
    command: InitCommand | MutateCommand
    given: Mapping[str, ValueClass] = {}
    if isinstance(step, LoadedInitStep):
        command = InitCommand(
            point.session,
            step.initiator,
            step.action_type,
            writes={},
            source=step.source,
            links={link: roles[role] for link, role in step.links.items()},
            filters=step.filters,
        )
        entity_type = pack.action_types[step.action_type].referent_type
        avoid = held_later_per_relation(later, registry, pack, entity_type)
        # The lure stays one: the end it makes takes none of the held pair's
        # values.
        if step.creates == off.role:
            avoid[off.relation] = avoid[off.relation] | off.values
        given = tried.anchors.get(step.creates, {})
        kind = SlotKind.INIT
    else:
        referent = roles[step.referent]
        command = MutateCommand(
            point.session,
            step.initiator,
            step.action_type,
            referent=referent,
            source=step.source,
        )
        action = pack.action_types[step.action_type]
        assert isinstance(action, MutateAction)
        avoid = {
            action.relation: held_later(
                later, registry, pack, action.referent_type, action.relation
            )
        }
        # The lure stays one: its end takes none of the held pair's values.
        if (step.referent, action.relation) == (off.role, off.relation):
            avoid[action.relation] |= off.values
        kind = SlotKind.UPDATE

    filled = factory.fill(command, registry, avoid, given=given)
    if filled is FillRefusal.EXCLUSION_LIST_EMPTY:
        return Refused(PlacementRefusal.EXCLUSION_LIST_EMPTY)
    if isinstance(filled, FillRefusal):
        return _Unfilled.UNFILLED
    if isinstance(filled, Refusal):
        return refused_by_predicate(filled)

    mirrored = IntentStep(tried.intent.name, number, run.instance)
    outcome = run.step(point, run.next_slot(kind), filled, mirrored)
    if isinstance(outcome, Refused):
        return outcome

    if isinstance(step, LoadedInitStep):
        (event, *_) = outcome.accepted.records
        assert isinstance(event, InitEvent)
        # An end that the INIT fixes or copies onto a held value, or leaves
        # unwritten, makes no lure: its value is no other answer.
        if step.creates == off.role:
            value = event.writes.get(off.relation)
            if value is None or value in off.values:
                return _Unfilled.UNFILLED
        roles[step.creates] = event.new_id

    return None


def _branches(step: LoadedIntentStep) -> list[tuple[LoadedStep, ...]]:
    """The step's runs: one per alternative of a `one_of`, else itself."""

    if isinstance(step, LoadedOneOf):
        return [alternative.steps for alternative in step.alternatives]

    return [(step,)]


def _points(
    groups: Mapping[int, tuple[int, ...]],
    sessions: list[int],
    stream: random.Random,
) -> Iterator[SlotPoint]:
    """The slot points of the sessions, sessions and boundaries shuffled."""

    sessions = list(sessions)
    stream.shuffle(sessions)

    for session in sessions:
        points = [
            SlotPoint(session, after) for after in groups.get(session, (-1,))
        ]
        stream.shuffle(points)
        yield from points
