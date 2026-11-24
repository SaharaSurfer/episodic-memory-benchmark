from collections.abc import Iterable, Iterator, Mapping, Set
from dataclasses import dataclass

from mbench.core.values.protocol import ValueClass
from mbench.packs.checks import check_pack
from mbench.packs.declared import (
    ANY,
    Created,
    DisclosureStep,
    Each,
    EventStep,
    Existing,
    Fixed,
    Init,
    Intent,
    IntentStep,
    LiveCapBounds,
    Move,
    OneOf,
    Pack,
    Sampled,
    Step,
    TypeBlock,
)
from mbench.packs.spec import (
    ActionType,
    ByType,
    Copy,
    CopyLink,
    EntityType,
    Eta,
    Framing,
    InitAction,
    LiveCapRange,
    LoadedAlt,
    LoadedDisclosureStep,
    LoadedEventStep,
    LoadedIntent,
    LoadedIntentStep,
    LoadedOneOf,
    LoadedPack,
    LoadedRole,
    LoadedStep,
    MutateAction,
    RoleFilter,
    Source,
    Speaker,
    Window,
    default_source,
)


def load(pack: Pack) -> LoadedPack:
    """The pack as the core reads it, its ActionTypes derived."""

    actions = check_pack(pack, _action_types)

    entity_types = [
        _entity_type(block, actions[block.name]) for block in pack.types
    ]
    action_types = [action for typed in actions.values() for action in typed]
    # Per INIT, the type of the entity it makes.
    init_types = {
        action.name: action.referent_type
        for action in action_types
        if isinstance(action, InitAction)
    }
    dialogue = pack.dialogue
    speakers = {
        speaker.id: Speaker(speaker.id, speaker.represents)
        for speaker in dialogue.speakers
    }

    return LoadedPack(
        entity_types={entity.name: entity for entity in entity_types},
        action_types={action.name: action for action in action_types},
        actors={actor.name: actor for actor in dialogue.actors},
        speakers=speakers,
        sources={source.id: source for source in dialogue.sources},
        owner=dialogue.owner,
        role_filters={
            role_filter.name: role_filter
            for intent in pack.intents
            for role_filter in _role_filters(intent, init_types)
        },
        framings=_framings(
            (action.name for action in action_types),
            pack.intents,
            speakers.values(),
            dialogue.sources,
        ),
        intents={
            intent.name: _loaded_intent(intent, init_types)
            for intent in pack.intents
        },
        live_caps={
            entity_type: _live_cap_range(bounds)
            for entity_type, bounds in pack.live_caps.items()
            if bounds is not None
        },
        pools=pack.values.pools,
        init_samplers=pack.values.init_samplers,
        step_samplers=pack.values.step_samplers,
    )


def _live_cap_range(bounds: LiveCapBounds) -> LiveCapRange:
    """The range a type's live cap is drawn from, both bounds included."""

    lo, hi = bounds

    return LiveCapRange(lo, hi)


def _entity_type(
    block: TypeBlock, actions: tuple[ActionType, ...]
) -> EntityType:
    """The type's relations with their classes, links, anchor and statuses."""

    return EntityType(
        block.name,
        relations={name: rel.cls for name, rel in block.relations.items()},
        status=block.status,
        terminal=_terminal_statuses(block.status, actions),
        links=block.links,
        anchor=block.anchor,
        nameable=block.nameable,
    )


def _terminal_statuses(
    status: str | None, actions: tuple[ActionType, ...]
) -> frozenset[ValueClass]:
    """The statuses an entity can reach, by INIT or move, but never leave."""

    if status is None:
        return frozenset()

    reached = set[ValueClass]()
    left = set[ValueClass]()

    for action in actions:
        if isinstance(action, InitAction) and status in action.fixes:
            reached.add(action.fixes[status])
        # A move fixes the status it writes, and gates on those it leaves.
        elif (
            isinstance(action, MutateAction)
            and action.relation == status
            and action.fixes is not None
        ):
            reached.add(action.fixes)
            left |= action.gate[status]

    return frozenset(reached - left)


def _action_types(block: TypeBlock) -> Iterator[ActionType]:
    """The MUTATEs the type's relations name, its status moves, its INITs."""

    for relation, rel in block.relations.items():
        if rel.extended_by is not None:
            yield MutateAction(
                rel.extended_by,
                referent_type=block.name,
                relation=relation,
                gate=rel.gate,
            )

    if block.status is not None:
        for move in block.status_moves:
            yield _move_action(block.name, block.status, move)

    for init in block.inits:
        yield _init_action(block, init)


def _move_action(entity_type: str, status: str, move: Move) -> MutateAction:
    """The MUTATE writing the move's target, gated on its source statuses."""

    return MutateAction(
        move.name,
        referent_type=entity_type,
        relation=status,
        gate={**move.gate, status: frozenset(move.from_)},
        fixes=move.to,
    )


def _init_action(block: TypeBlock, init: Init) -> InitAction:
    """The INIT on its block's type, its links, fixed and derived values."""

    fixes: dict[str, ValueClass] = {}
    derives: dict[str, Copy | ByType] = {}
    copied_links: dict[str, CopyLink] = {}

    for name, provenance in init.provenance.items():
        match provenance:
            # The values block holds the sampler, the action keeps nothing.
            case Sampled():
                pass
            case Fixed(value):
                fixes[name] = value
            case Copy() | ByType():
                derives[name] = provenance
            case CopyLink():
                copied_links[name] = provenance

    if block.status is not None and init.entry is not None:
        fixes[block.status] = init.entry

    return InitAction(
        init.name,
        referent_type=block.name,
        links=init.links,
        fixes=fixes,
        derives=derives,
        copied_links=copied_links,
    )


def _role_filters(
    intent: Intent, init_types: Mapping[str, str]
) -> Iterator[RoleFilter]:
    """A filter per role with one, named by the intent and the role."""

    for name, role in intent.roles.items():
        where = role.where
        if where is None:
            continue

        entity_type = (
            _created_type(intent, name, init_types)
            if isinstance(role, Created)
            else _loaded_type(role)
        )
        yield RoleFilter(
            _filter_name(intent, name),
            entity_type,
            values=where.values,
            live=where.live,
            no_live_linkers=where.no_live_linkers,
            of=where.of,
        )


def _filter_name(intent: Intent, role: str) -> str:
    """The name the pack holds the role's filter under."""

    return f"{intent.name}.{role}"


def _loaded_type(role: Existing | Each) -> str | None:
    """The role's type, None for one left open."""

    return None if role.entity_type is ANY else role.entity_type


def _created_type(
    intent: Intent, role: str, init_types: Mapping[str, str]
) -> str | None:
    """The type the first INIT creating the role makes."""

    # None only where no INIT creates the role, which the step checks
    # refuse: a `creates` on a step whose ActionType is unknown or no INIT.
    return next(
        (
            init_types[step.action_type]
            for step in intent.every_step()
            if isinstance(step, EventStep)
            and step.creates == role
            and step.action_type in init_types
        ),
        None,
    )


def _loaded_intent(
    intent: Intent, init_types: Mapping[str, str]
) -> LoadedIntent:
    """The intent with its roles' types and its steps, in order."""

    # A created role is filled by its step, not by a binding.
    bound = {
        name: role
        for name, role in intent.roles.items()
        if not isinstance(role, Created)
    }
    named = _EndpointNames(
        filters={
            name: _filter_name(intent, name)
            for name, role in intent.roles.items()
            if role.where is not None
        },
        inits=init_types.keys(),
    )

    return LoadedIntent(
        intent.name,
        roles={
            name: LoadedRole(_loaded_type(role), each=isinstance(role, Each))
            for name, role in bound.items()
        },
        steps=tuple(_loaded_intent_step(step, named) for step in intent.steps),
    )


@dataclass(frozen=True)
class _EndpointNames:
    """What an INIT step needs to name its endpoints' filters."""

    # Per role with a filter, the filter's name.
    filters: Mapping[str, str]
    # The ActionTypes whose steps name their endpoints' filters.
    inits: Set[str]


def _framings(
    action_names: Iterable[str],
    intents: Iterable[Intent],
    speakers: Iterable[Speaker],
    sources: Iterable[Source],
) -> Mapping[str, tuple[Framing, ...]]:
    """Per ActionType, the distinct ways its intent steps frame it."""

    # Dicts as ordered sets, so the framings keep the order first written.
    framings: dict[str, dict[Framing, None]] = {
        name: {} for name in action_names
    }
    speaking = tuple(speakers)
    documents = tuple(sources)

    # A READ is the core's, so a `DisclosureStep` frames no ActionType.
    for intent in intents:
        for step in intent.every_step():
            if isinstance(step, EventStep):
                source = default_source(
                    step.initiator, step.source, speaking, documents
                )
                framing = Framing(step.initiator, source)
                # An undeclared ActionType is kept, for the pack to refuse.
                framings.setdefault(step.action_type, {})[framing] = None

    return {name: tuple(group) for name, group in framings.items()}


def _loaded_intent_step(
    step: IntentStep, named: _EndpointNames
) -> LoadedIntentStep:
    """The step, or the `one_of` with each alternative's steps, for the core."""

    if not isinstance(step, OneOf):
        return _loaded_step(step, named)

    alternatives = tuple(
        LoadedAlt(
            tuple(_loaded_step(inner, named) for inner in alternative.steps),
            weight=alternative.weight,
        )
        for alternative in step.alternatives
    )

    return LoadedOneOf(alternatives, window=_window(step), eta=_eta(step))


def _loaded_step(step: Step, named: _EndpointNames) -> LoadedStep:
    """The step's ActionType or role, its roles and framing, for the core."""

    if isinstance(step, DisclosureStep):
        return LoadedDisclosureStep(
            step.role,
            initiator=step.initiator,
            source=step.source,
            window=_window(step),
            eta=_eta(step),
        )

    return LoadedEventStep(
        step.action_type,
        initiator=step.initiator,
        referent=step.referent,
        creates=step.creates,
        links=step.linked_roles,
        filters=_endpoint_filters(step, named),
        source=step.source,
        window=_window(step),
        eta=_eta(step),
    )


def _endpoint_filters(step: EventStep, named: _EndpointNames) -> dict[str, str]:
    """Per checked link of an INIT step, its role's filter, if it has one."""

    # A MUTATE's command names no endpoint, so no filter either.
    if step.action_type not in named.inits:
        return {}

    return {
        link: named.filters[role]
        for link, role in step.checked_links.items()
        if role in named.filters
    }


def _window(step: IntentStep) -> Window | None:
    """The step's window, None for a step running with the one before it."""

    # The window check makes `after` and `then` both given or both not.
    if step.after is None or step.then is None:
        return None

    fewest, most = step.after

    return Window(fewest, most, step.then)


def _eta(step: IntentStep) -> Eta | None:
    """The step's ETA, None for one with no bound."""

    if step.eta is None or step.eta == (None, None):
        return None

    lo, hi = step.eta

    return Eta(lo, hi)
