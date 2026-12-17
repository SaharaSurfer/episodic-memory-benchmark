from collections.abc import Iterator, Mapping

from mbench.packs.checks.run import check, judge_shapes, resolve_names
from mbench.packs.declared import (
    ANY,
    AnyType,
    Created,
    DisclosureStep,
    Each,
    InitStep,
    LiveCapBounds,
    MutateStep,
    OneOf,
    Pack,
    Step,
    TypeBlock,
)
from mbench.packs.resolved import ResolvedIntent, ResolvedPack
from mbench.packs.spec import (
    EntityType,
    Eta,
    IdleRange,
    LiveCapRange,
    LoadedAlt,
    LoadedDisclosureStep,
    LoadedInitStep,
    LoadedIntent,
    LoadedIntentStep,
    LoadedMutateStep,
    LoadedOneOf,
    LoadedPack,
    LoadedRole,
    LoadedStep,
    RoleFilter,
    Window,
)


def load(pack: Pack) -> LoadedPack:
    """The pack as the core reads it, once it passes its load checks."""

    personas = resolve_names(pack)
    resolved = ResolvedPack.of(pack, personas)
    check(resolved, personas)

    dialogue = pack.dialogue

    loaded = LoadedPack(
        entity_types={
            block.name: _entity_type(block, resolved) for block in pack.types
        },
        action_types=resolved.action_types,
        actors={actor.name: actor for actor in dialogue.actors},
        speakers={speaker.id: speaker for speaker in resolved.speakers},
        sources={source.id: source for source in dialogue.sources},
        owner=dialogue.owner,
        started_by=dialogue.started_by,
        occasion=dialogue.occasion,
        role_filters={
            role_filter.name: role_filter
            for intent in resolved.intents.values()
            for role_filter in _role_filters(intent)
        },
        framings=resolved.framings,
        intents={
            name: _loaded_intent(intent)
            for name, intent in resolved.intents.items()
        },
        live_caps={
            entity_type: _live_cap_range(bounds)
            for entity_type, bounds in pack.live_caps.items()
            if bounds is not None
        },
        idle_range=None
        if pack.idle_range is None
        else IdleRange(*pack.idle_range),
        pools=pack.values.pools,
        init_samplers=pack.values.init_samplers,
        step_samplers=pack.values.step_samplers,
        wording=pack.wording,
    )

    # The recipes, and the decoy weights with them, are judged against the
    # intents as loaded, which a pack with no behaviour block, such as a
    # test fixture, has none of.
    if pack.behaviour is None:
        return loaded

    return judge_shapes(loaded, pack.decoy_weights, pack.conflict_weight)


def _live_cap_range(bounds: LiveCapBounds) -> LiveCapRange:
    """The range a type's live cap is drawn from, both bounds included."""

    lo, hi = bounds

    return LiveCapRange(lo, hi)


def _entity_type(block: TypeBlock, resolved: ResolvedPack) -> EntityType:
    """The type's relations with their classes, links, anchor and statuses."""

    return EntityType(
        block.name,
        relations={name: rel.cls for name, rel in block.relations.items()},
        status=block.status,
        terminal=resolved.terminal[block.name],
        links=block.links,
        anchor=block.anchor,
        nameable=block.nameable,
        askable=frozenset(
            name for name, rel in block.relations.items() if rel.askable
        ),
        own_date=block.own_date,
    )


def _role_filters(resolved: ResolvedIntent) -> Iterator[RoleFilter]:
    """A filter per role with one, named by the intent and the role."""

    intent = resolved.intent

    for name, role in intent.roles.items():
        where = role.where
        if where is None:
            continue

        yield RoleFilter(
            _filter_name(intent.name, name),
            _loaded_type(resolved.role_types[name]),
            values=where.values,
            live=where.live,
            no_live_linkers=where.no_live_linkers,
            of=where.of,
        )


def _filter_name(intent: str, role: str) -> str:
    """The name the pack holds the role's filter under."""

    return f"{intent}.{role}"


def _loaded_type(entity_type: str | AnyType) -> str | None:
    """The role's type, None for one left open."""

    return None if entity_type is ANY else entity_type


def _loaded_intent(resolved: ResolvedIntent) -> LoadedIntent:
    """The intent with its roles' types and its steps, in order."""

    intent = resolved.intent
    # A created role is filled by its step, not by a binding.
    bound = {
        name: role
        for name, role in intent.roles.items()
        if not isinstance(role, Created)
    }
    # Per role with a filter, the filter's name.
    filters = {
        name: _filter_name(intent.name, name)
        for name, role in intent.roles.items()
        if role.where is not None
    }

    return LoadedIntent(
        intent.name,
        roles={
            name: LoadedRole(
                _loaded_type(resolved.role_types[name]),
                each=isinstance(role, Each),
                filter=filters.get(name),
            )
            for name, role in bound.items()
        },
        steps=tuple(
            _loaded_intent_step(number, resolved, filters)
            for number in range(len(intent.steps))
        ),
    )


def _loaded_intent_step(
    number: int, resolved: ResolvedIntent, filters: Mapping[str, str]
) -> LoadedIntentStep:
    """The step, or the `one_of` with each alternative's steps, for the core."""

    step = resolved.intent.steps[number]
    window, eta = resolved.windows[number], resolved.etas[number]

    if not isinstance(step, OneOf):
        return _loaded_step(step, filters, window, eta)

    # A step inside an alternative runs with its `one_of`, so it has no
    # window of its own.
    alternatives = tuple(
        LoadedAlt(
            tuple(
                _loaded_step(inner, filters, None, None)
                for inner in alternative.steps
            ),
            weight=alternative.weight,
        )
        for alternative in step.alternatives
    )

    return LoadedOneOf(alternatives, window=window, eta=eta)


def _loaded_step(
    step: Step,
    filters: Mapping[str, str],
    window: Window | None,
    eta: Eta | None,
) -> LoadedStep:
    """The step's ActionType or role, its roles and framing, for the core."""

    if isinstance(step, DisclosureStep):
        return LoadedDisclosureStep(
            step.role,
            initiator=step.initiator,
            source=step.source,
            window=window,
            eta=eta,
        )

    if isinstance(step, MutateStep):
        return LoadedMutateStep(
            step.action_type,
            initiator=step.initiator,
            referent=step.referent,
            source=step.source,
            window=window,
            eta=eta,
        )

    return LoadedInitStep(
        step.action_type,
        initiator=step.initiator,
        creates=step.creates,
        links=step.linked_roles,
        filters=_endpoint_filters(step, filters),
        source=step.source,
        window=window,
        eta=eta,
    )


def _endpoint_filters(
    step: InitStep, filters: Mapping[str, str]
) -> dict[str, str]:
    """Per checked link of the step, its role's filter, if it has one."""

    return {
        link: filters[role]
        for link, role in step.checked_links.items()
        if role in filters
    }
