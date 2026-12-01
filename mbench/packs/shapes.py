from collections.abc import Iterator
from dataclasses import dataclass

from mbench.core.recipes import RecipeName
from mbench.core.records.log import IntentStep
from mbench.packs.spec import (
    BindingType,
    Copy,
    Direction,
    HopType,
    InitAction,
    LoadedDisclosureStep,
    LoadedInitStep,
    LoadedIntent,
    LoadedIntentStep,
    LoadedMutateStep,
    LoadedOneOf,
    LoadedPack,
    LoadedStep,
    MutateAction,
    RecipeBinding,
)

# The recipes the shape check judges per binding type.
JUDGED = frozenset(
    {
        RecipeName.LURE,
        RecipeName.LURE_FAR_HOLDER,
        RecipeName.LURE_FRESH_HOLDER,
    }
)


# The recipes injecting a MUTATE alone, which a MUTATE ActionType the
# check disables is lost to.
MUTATE_RECIPES = (
    RecipeName.TOP_UP,
    RecipeName.LURE_UPDATE,
    RecipeName.AGREEING_DECOY,
)


@dataclass(frozen=True)
class Arc:
    """An arc a lure may mirror, and its steps making the lure and its end."""

    # The first step, numbered as instance 0: a run numbers it as its own.
    mirrored: IntentStep
    step: LoadedInitStep
    # The step making the lure: the first, or a step of its forced tail.
    lure: LoadedInitStep
    # The role of the lure's path's end, whose pair it holds: the lure's own
    # at hops 0, and an existing role's for a far holder.
    end: str


def checked(pack: LoadedPack) -> tuple[RecipeBinding, ...]:
    """Every (recipe, binding type) a target of the pack could need filled."""

    # Only the lure recipes: each makes an entity, whose INIT has links. A
    # MUTATE has none, so its ActionType is its whole shape, judged by
    # `disabled_mutates`. A conflict's contest is the core's own: no intent
    # writes a contested value.
    found: list[RecipeBinding] = []

    # A lure is a lookalike of the named entity, so of a nameable type, and
    # its path ends on a relation a question may ask.
    for named in pack.entity_types.values():
        if not named.nameable:
            continue
        if named.askable:
            found.append((RecipeName.LURE, BindingType(named.name)))
        for hop in _hops(pack, named.name):
            binding = BindingType(named.name, hop)
            # An existing holder's links are written, so a new lure can
            # take one only where the hop's link leaves the lure.
            if hop.direction is Direction.FORWARD:
                found.append((RecipeName.LURE_FAR_HOLDER, binding))
            found.append((RecipeName.LURE_FRESH_HOLDER, binding))

    return tuple(found)


def enabled(pack: LoadedPack) -> frozenset[RecipeBinding]:
    """The checked (recipe, binding type) pairs some intent has the shape of."""

    return frozenset(
        (recipe, binding)
        for recipe, binding in checked(pack)
        if arcs(pack, recipe, binding)
    )


def disabled(pack: LoadedPack) -> tuple[RecipeBinding, ...]:
    """The checked (recipe, binding type) pairs the pack doesn't enable."""

    return tuple(
        pair for pair in checked(pack) if pair not in pack.enabled_recipes
    )


def mutate_steps(
    pack: LoadedPack, *, shaped: bool
) -> Iterator[tuple[LoadedIntent, int, LoadedMutateStep]]:
    """Each MUTATE step and its number; if shaped, the ones injectable alone."""

    # An injected MUTATE carries nothing with it, so it may mirror only a
    # step whose arc it leaves no step out of: else the step would appear
    # without what always comes with it in the backbone.
    for intent in pack.intents.values():
        for number, top in enumerate(intent.steps):
            # A `one_of` is one step, whatever alternative ran.
            for run in _branches(top):
                for step in run:
                    if isinstance(step, LoadedMutateStep) and (
                        not shaped or _alone(intent, number, run, step.referent)
                    ):
                        yield intent, number, step


def disabled_mutates(pack: LoadedPack) -> tuple[str, ...]:
    """The MUTATE ActionTypes with no shaped step, in declaration order."""

    shaped = {
        step.action_type for _, _, step in mutate_steps(pack, shaped=True)
    }

    return tuple(
        name
        for name, action in pack.action_types.items()
        if isinstance(action, MutateAction) and name not in shaped
    )


def arcs(
    pack: LoadedPack, recipe: RecipeName, binding: BindingType
) -> tuple[Arc, ...]:
    """The arcs the recipe may mirror for the binding type, in a fixed order."""

    if recipe is RecipeName.LURE_FAR_HOLDER:
        return tuple(_on_existing_holder(pack, binding))
    if recipe in (RecipeName.LURE, RecipeName.LURE_FRESH_HOLDER):
        # The lure's path's end is the lure itself at hops 0, and made with
        # it at hops 1.
        assert (binding.hop is None) == (recipe is RecipeName.LURE)
        return tuple(_with_own_end(pack, binding))

    raise ValueError(f"{recipe} has no shape judged against the intents")


def end_makers(pack: LoadedPack, arc: Arc) -> tuple[LoadedInitStep, ...]:
    """Each INIT step of the arc's intent making its end, in any alternative."""

    # None for a far holder's arc: its end exists before the lure.
    intent = pack.intents[arc.mirrored.intent]

    return tuple(
        step
        for top in intent.steps
        for run in _branches(top)
        for step in run
        if isinstance(step, LoadedInitStep) and step.creates == arc.end
    )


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


def _hops(pack: LoadedPack, named: str) -> Iterator[HopType]:
    """Every hop from the type to a type with a relation a question asks."""

    for declaring in pack.entity_types.values():
        for link, targets in declaring.links.items():
            # Forward, the named type declares the link; backward, the
            # holder does, pointing at the named type.
            if declaring.name == named:
                for target in sorted(targets):
                    if pack.entity_types[target].askable:
                        yield HopType(link, Direction.FORWARD, target)
            if named in targets and declaring.askable:
                yield HopType(link, Direction.BACKWARD, declaring.name)


def _with_own_end(pack: LoadedPack, binding: BindingType) -> Iterator[Arc]:
    """The arcs making a lure and, at hops 1, its end: `LURE`, fresh holder."""

    # The lure and, at hops 1, its new end are bound to no other entity, so
    # the arc's first step names no link. Nothing is injected with it but
    # its forced tail, so the step is alone in its step group.
    hop = binding.hop

    for intent in pack.intents.values():
        step = intent.steps[0]
        if not (
            isinstance(step, LoadedInitStep)
            and _made_type(pack, step) == _first_type(binding)
            and not step.links
            and intent.step_groups[0] == (0,)
            and carriable(intent)
        ):
            continue
        mirrored = IntentStep(intent.name, 0, 0)
        if hop is None:
            yield Arc(mirrored, step, step, step.creates)
            continue
        other = _other(pack, binding, hop, intent, step)
        if other is None:
            continue
        # Forward, the lure's link leaves it for its end; backward, its
        # end's link leaves the end for it.
        arc = (
            Arc(mirrored, step, other, step.creates)
            if hop.direction is Direction.FORWARD
            else Arc(mirrored, step, step, other.creates)
        )
        # An anchor part the lure copies from its new end would be no edit
        # of the named entity's.
        if not _copies_anchor(pack, binding, arc.lure):
            yield arc


def _on_existing_holder(
    pack: LoadedPack, binding: BindingType
) -> Iterator[Arc]:
    """The arcs making a lure linked to an existing holder: far holder."""

    hop = binding.hop
    assert hop is not None and hop.direction is Direction.FORWARD

    # The lure's INIT links to the holder alone, bound up front by a role of
    # the holder's type. Nothing is injected with it but its forced tail,
    # so the step is first in its arc and alone in its step group.
    for intent in pack.intents.values():
        step = intent.steps[0]
        if not (
            isinstance(step, LoadedInitStep)
            and _made_type(pack, step) == binding.named
            and intent.step_groups[0] == (0,)
        ):
            continue
        role = step.links.get(hop.link)
        bound = None if role is None else intent.roles.get(role)
        if (
            role is None
            or dict(step.links) != {hop.link: role}
            or bound is None
            or bound.entity_type != hop.holder
            or bound.each
            or not carriable(intent, frozenset({role}))
            # An anchor part the lure copies from its holder would be no
            # edit of the named entity's.
            or _copies_anchor(pack, binding, step)
        ):
            continue
        yield Arc(IntentStep(intent.name, 0, 0), step, step, role)


def _alone(
    intent: LoadedIntent,
    number: int,
    run: tuple[LoadedStep, ...],
    role: str,
) -> bool:
    """Whether every step the MUTATE needs acts on its role's entity."""

    # The run is the step's own alternative, all landing with it, or the
    # step itself. A step on the same entity counts as present, as its
    # existence or state shows it happened; one on another is left out. A
    # step on an `Each` role is needed, though the role may bind nothing.
    (group,) = (g for g in intent.step_groups if number in g)
    needed = sorted({*range(number), *group} - {number})

    # Every alternative of a `one_of` is a path the backbone takes, so one
    # whose steps are all on the entity will do.
    return _on(run, role) and all(
        any(_on(branch, role) for branch in _branches(intent.steps[other]))
        for other in needed
    )


def _on(steps: tuple[LoadedStep, ...], role: str) -> bool:
    """Whether every step acts on the role's entity, an INIT by making it."""

    return all(
        (step.creates if isinstance(step, LoadedInitStep) else step.acts_on)
        == role
        for step in steps
    )


def _made_type(pack: LoadedPack, step: LoadedInitStep) -> str:
    """The type of the entity the INIT step makes."""

    return pack.action_types[step.action_type].referent_type


def _first_type(binding: BindingType) -> str:
    """The type of the entity a lure's recipe makes first."""

    # The entity the hop's link leaves is made on the other, so second.
    hop = binding.hop
    if hop is not None and hop.direction is Direction.FORWARD:
        return hop.holder

    return binding.named


def _other(
    pack: LoadedPack,
    binding: BindingType,
    hop: HopType,
    intent: LoadedIntent,
    first: LoadedInitStep,
) -> LoadedInitStep | None:
    """The forced tail's INIT making the lure's other entity, on the first."""

    other_type = (
        binding.named if hop.direction is Direction.FORWARD else hop.holder
    )

    # Linked to the first by the hop's link alone, so it needs no other
    # binding; a `one_of` might not make it.
    for group in tail_groups(intent):
        for number in intent.step_groups[group]:
            step = intent.steps[number]
            if (
                isinstance(step, LoadedInitStep)
                and _made_type(pack, step) == other_type
                and dict(step.links) == {hop.link: first.creates}
            ):
                return step

    return None


def _copies_anchor(
    pack: LoadedPack, binding: BindingType, step: LoadedInitStep
) -> bool:
    """Whether the INIT copies a part of the named type's anchor."""

    action = pack.action_types[step.action_type]
    assert isinstance(action, InitAction)
    anchor = pack.entity_types[binding.named].anchor

    return any(isinstance(action.derives.get(part), Copy) for part in anchor)


def _branches(step: LoadedIntentStep) -> list[tuple[LoadedStep, ...]]:
    """The step's runs: one per alternative of a `one_of`, else itself."""

    if isinstance(step, LoadedOneOf):
        return [alternative.steps for alternative in step.alternatives]

    return [(step,)]
