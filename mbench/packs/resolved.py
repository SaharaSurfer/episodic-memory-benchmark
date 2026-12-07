from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Self

from mbench.core.records.frozen import freeze_fields
from mbench.core.values.protocol import ValueClass
from mbench.packs.declared import (
    AnyType,
    Created,
    Fixed,
    Init,
    InitStep,
    Intent,
    IntentStep,
    Move,
    MutateStep,
    Pack,
    Sampled,
    TypeBlock,
)
from mbench.packs.spec import (
    ActionType,
    ByType,
    Copy,
    CopyLink,
    Eta,
    Framing,
    InitAction,
    MutateAction,
    PersonasBySpeaker,
    Speaker,
    Window,
    default_source,
    step_groups,
)


@dataclass(frozen=True)
class ResolvedIntent:
    """An intent with what its declared form leaves implicit, by step number.

    A fact a mistake leaves undefined is absent, as on `ResolvedPack`.
    """

    intent: Intent
    # Per role whose type is known, its type, `ANY` for one left open. A
    # role created by a step running no INIT has none.
    role_types: Mapping[str, str | AnyType]
    # The step numbers landing in each session the intent runs in, split at
    # each step declaring any part of a window.
    step_groups: tuple[tuple[int, ...], ...]
    # Per step, its window, None for a step running with the one before it
    # or one whose window is malformed.
    windows: tuple[Window | None, ...]
    # Per step, its ETA, None for one with no bound.
    etas: tuple[Eta | None, ...]
    # The steps whose window, ETA and `then` don't fit together or the
    # step's place, so where they run is undefined.
    malformed: frozenset[int]

    def __post_init__(self) -> None:
        """Hold the role types and malformed steps read-only."""

        freeze_fields(self)

    @classmethod
    def of(cls, intent: Intent, pack: Pack) -> Self:
        """The intent's role types, step groups, windows and ETAs."""

        malformed = frozenset(
            number
            for number, step in enumerate(intent.steps)
            if not _window_well_formed(step, first=number == 0)
        )

        return cls(
            intent,
            role_types=role_types(intent, pack),
            step_groups=step_groups(
                declares_window(step) for step in intent.steps
            ),
            windows=tuple(
                None if number in malformed else _window(step)
                for number, step in enumerate(intent.steps)
            ),
            etas=tuple(_eta(step) for step in intent.steps),
            malformed=malformed,
        )


@dataclass(frozen=True)
class ResolvedPack:
    """A declared pack past name resolution, with every fact derived from it.

    The load checks read it, and the loaded pack is built from it. It is
    built for any pack whose names resolve, including one that fails its
    checks, so no derivation raises on a broken rule: where a mistake
    leaves a fact undefined the fact is absent, and the check owning the
    mistake reports it.
    """

    pack: Pack
    blocks: Mapping[str, TypeBlock]
    # Per type, the ActionTypes its block declares; then every ActionType
    # by name, and the INITs among them.
    actions: Mapping[str, tuple[ActionType, ...]]
    action_types: Mapping[str, ActionType]
    inits: Mapping[str, InitAction]
    # Per type, every status its ActionTypes start an entity at, reach or
    # leave, and those reached but never left; both empty for a type with
    # no status.
    statuses: Mapping[str, frozenset[ValueClass]]
    terminal: Mapping[str, frozenset[ValueClass]]
    intents: Mapping[str, ResolvedIntent]
    # Per ActionType, the distinct ways the intents' steps frame it.
    framings: Mapping[str, tuple[Framing, ...]]
    speakers: tuple[Speaker, ...]

    def __post_init__(self) -> None:
        """Hold the lookups read-only."""

        freeze_fields(self)

    @classmethod
    def of(cls, pack: Pack, personas: PersonasBySpeaker) -> Self:
        """The pack, with each speaker's personas, and every derived fact."""

        actions = {
            block.name: tuple(_action_types(block)) for block in pack.types
        }
        action_types = {
            action.name: action
            for typed in actions.values()
            for action in typed
        }
        speakers = tuple(
            Speaker(
                speaker.id,
                represents=speaker.represents,
                role=speaker.role,
                personas=personas[speaker.id],
                draw=speaker.draw,
                asks=speaker.asks,
            )
            for speaker in pack.dialogue.speakers
        )
        moves = {
            block.name: _reached_and_left(block.status, actions[block.name])
            for block in pack.types
        }

        return cls(
            pack=pack,
            blocks={block.name: block for block in pack.types},
            actions=actions,
            action_types=action_types,
            inits={
                name: action
                for name, action in action_types.items()
                if isinstance(action, InitAction)
            },
            statuses={
                name: reached | left for name, (reached, left) in moves.items()
            },
            terminal={
                name: reached - left for name, (reached, left) in moves.items()
            },
            intents={
                intent.name: ResolvedIntent.of(intent, pack)
                for intent in pack.intents
            },
            framings=_framings(pack, action_types, speakers),
            speakers=speakers,
        )


def role_types(intent: Intent, pack: Pack) -> dict[str, str | AnyType]:
    """Per role of the intent whose type is known, its type or `ANY`."""

    # Reads no name it must find, so name resolution reads it too, a
    # declared type included that no block has.
    makers = {
        init.name: block.name for block in pack.types for init in block.inits
    }
    found: dict[str, str | AnyType] = {
        name: role.entity_type
        for name, role in intent.roles.items()
        if not isinstance(role, Created)
    }

    # A created role is of the type the first INIT creating it makes; a
    # role also declared, which name resolution refuses, keeps its type.
    for step in intent.every_step():
        if isinstance(step, InitStep) and step.action_type in makers:
            found.setdefault(step.creates, makers[step.action_type])

    return found


def declares_window(step: IntentStep) -> bool:
    """Whether the step declares a window, its `then` or a bounded ETA."""

    # An ETA with no bound is no ETA, so it declares no window.
    return (
        step.after is not None
        or step.then is not None
        or step.eta not in (None, (None, None))
    )


def _window_well_formed(step: IntentStep, first: bool) -> bool:
    """Whether the step's window, ETA and `then` fit together and its place."""

    if step.after is None:
        return not declares_window(step)

    fewest, most = step.after

    return step.then is not None and not first and 1 <= fewest <= most


def _window(step: IntentStep) -> Window | None:
    """The step's window, None for a step running with the one before it."""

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


def _reached_and_left(
    status: str | None, actions: tuple[ActionType, ...]
) -> tuple[frozenset[ValueClass], frozenset[ValueClass]]:
    """The statuses a type's INITs and moves reach, and those moves leave."""

    if status is None:
        return frozenset(), frozenset()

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

    return frozenset(reached), frozenset(left)


def _framings(
    pack: Pack,
    action_types: Mapping[str, ActionType],
    speakers: tuple[Speaker, ...],
) -> dict[str, tuple[Framing, ...]]:
    """Per ActionType, the distinct ways the pack's intent steps frame it."""

    # Dicts as ordered sets, so the framings keep the order first written.
    found: dict[str, dict[Framing, None]] = {name: {} for name in action_types}
    sources = pack.dialogue.sources

    # A READ is the core's, so a `DisclosureStep` frames no ActionType.
    for intent in pack.intents:
        for step in intent.every_step():
            if isinstance(step, InitStep | MutateStep):
                source = default_source(
                    step.initiator, step.source, speakers, sources
                )
                found[step.action_type][Framing(step.initiator, source)] = None

    return {name: tuple(group) for name, group in found.items()}
