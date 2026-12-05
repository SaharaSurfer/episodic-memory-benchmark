from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import KW_ONLY, dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Any

from mbench.core.records.frozen import freeze_fields
from mbench.core.values.protocol import ValueClass
from mbench.core.values.samplers import Block
from mbench.packs.spec import (
    Actor,
    ByType,
    Copy,
    CopyLink,
    Direction,
    FromValue,
    Gate,
    Linker,
    Pool,
    Source,
    Then,
)


@dataclass(frozen=True)
class Sampled:
    """A first value drawn by the INIT's sampler for the relation."""


@dataclass(frozen=True)
class Fixed:
    """A first value the INIT always writes."""

    value: ValueClass


# `Copy` and `ByType` derive a relation, `CopyLink` a link, from an endpoint.
type Provenance = Sampled | Fixed | Copy | ByType | CopyLink


@dataclass(frozen=True)
class Rel:
    """A relation of a type: its class, and the one MUTATE extending it."""

    cls: type[ValueClass]
    # Read by challenge construction and questions, not by the core.
    askable: bool = False
    # The name of the relation's only MUTATE, none for a chain of one value.
    extended_by: str | None = None
    # The values the referent must hold, per relation, for that MUTATE.
    gate: Gate = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Hold the gate read-only."""

        freeze_fields(self)


@dataclass(frozen=True)
class Move:
    """A status action: from which statuses it moves an entity, and to which."""

    name: str
    from_: tuple[ValueClass, ...]
    to: ValueClass
    # Values other relations must hold too, as a MUTATE's gate.
    gate: Gate = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Hold the gate read-only."""

        freeze_fields(self)


@dataclass(frozen=True)
class Init:
    """An INIT of the type, with one recipe for each relation it writes."""

    name: str
    # Per relation, and per link it copies, how the INIT sets it.
    provenance: Mapping[str, Provenance]
    # The status the INIT starts its entity at, none for a type without one.
    entry: ValueClass | None = None
    # The links its command names, each with the gate its endpoint must pass.
    links: Mapping[str, Gate] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Hold the recipes, links and their gates read-only."""

        freeze_fields(self)


@dataclass(frozen=True)
class TypeBlock:
    """One entity type with everything that writes it."""

    name: str
    relations: Mapping[str, Rel]
    # The relations that name an entity in words, in the order said.
    anchor: tuple[str, ...] = ()
    nameable: bool = False
    # Per link, the types it may point at.
    links: Mapping[str, frozenset[str]] = field(default_factory=dict)
    # The relation holding the status, which only the moves extend.
    status: str | None = None
    status_moves: tuple[Move, ...] = ()
    inits: tuple[Init, ...] = ()

    def __post_init__(self) -> None:
        """Hold the relations and links read-only."""

        freeze_fields(self)

    def action_type_names(self) -> Iterator[str]:
        """The ActionType names given, equal to the derived ones if it loads."""

        # As the author gave them, a duplicate or a move on a type with no
        # status included, so the name checks can report each. The recipe
        # check makes them equal, in order, the names of the ActionTypes the
        # resolved pack derives on every pack that loads.

        for rel in self.relations.values():
            if rel.extended_by is not None:
                yield rel.extended_by
        for move in self.status_moves:
            yield move.name
        for init in self.inits:
            yield init.name


@dataclass(frozen=True)
class Values:
    """The samplers and pools a pack draws its values from."""

    # First values per (INIT, relation), drawn in this order.
    init_samplers: Mapping[tuple[str, str], Block[Any]] = field(
        default_factory=dict
    )
    # Next values per (entity type, relation).
    step_samplers: Mapping[tuple[str, str], Block[Any]] = field(
        default_factory=dict
    )
    pools: Mapping[str, Pool[Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Hold the samplers and pools read-only."""

        freeze_fields(self)


class Draw(Enum):
    """How often a speaker draws a new persona from its pool."""

    PER_SCENARIO = auto()
    PER_SESSION = auto()


@dataclass(frozen=True)
class SpeakerBlock:
    """A party that talks, as its pack declares it."""

    id: str
    represents: str
    # Who the speaker is and what it may say, the same for every persona.
    role: str
    # The persona pool, a JSON object of `name` and `text` per line; the
    # path is relative to the pack's folder.
    personas: Path
    draw: Draw


@dataclass(frozen=True)
class Dialogue:
    """Who acts, who talks, who is quoted, and whose world it is."""

    actors: tuple[Actor, ...]
    speakers: tuple[SpeakerBlock, ...]
    # In declaration order, which decides the document a default falls to.
    sources: tuple[Source, ...]
    owner: str


@dataclass(frozen=True)
class Wording:
    """The phrases that put the pack's facts into words."""

    # Per ActionType, a verb phrase around the `{referent}` it acted on;
    # the broker's hint only, never a question's.
    verbs: Mapping[str, str]
    # Per (entity type, relation askable or a MUTATE updates), a noun
    # phrase naming the value of `{holder}`.
    noun_phrases: Mapping[tuple[str, str], str]
    # Per entity type, a template naming an entity by its `{anchor part}`s.
    mentions: Mapping[str, str]
    # Per entity type, how a question's hop names it.
    type_nouns: Mapping[str, str]
    # Per entity type, a passive phrase saying its `{referent}` was created,
    # true of every INIT of the type.
    init_phrases: Mapping[str, str]
    # Per (entity type, status value) a move writes, a passive phrase
    # saying its `{referent}` reached the status, true of every such move.
    status_phrases: Mapping[tuple[str, ValueClass], str]
    # Per (link, direction), a phrase for where the core's own hop phrase
    # reads badly.
    hops: Mapping[tuple[str, Direction], str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Hold every phrase table read-only."""

        freeze_fields(self)


@dataclass(frozen=True)
class Where:
    """A role filter as written: conditions an entity must all meet.

    Each field is one of the loaded filter's, which is a conjunction only,
    so the join `&` refuses what one filter can't hold.
    """

    # The values the entity must hold, one of each set, per relation.
    values: Gate = field(default_factory=dict)
    # Whether the entity's current status must be non-terminal.
    live: bool = False
    # The ways no live entity may point at the entity.
    no_live_linkers: tuple[Linker, ...] = ()
    # A role the entity must link to the binding of.
    of: str | None = None

    def __post_init__(self) -> None:
        """Hold the required values read-only."""

        freeze_fields(self)

    def __and__(self, other: "Where") -> "Where":
        """Both filters' conditions, refusing a second set for a relation."""

        # Two sets for one relation would be their intersection, which the
        # author should write as one.
        twice = sorted(self.values.keys() & other.values.keys())
        if twice:
            raise ValueError(f"a filter names relations twice: {twice}")
        if self.of is not None and other.of is not None:
            raise ValueError(
                f"a filter refers to two roles: {self.of}, {other.of}"
            )

        return Where(
            values={**self.values, **other.values},
            live=self.live or other.live,
            no_live_linkers=self.no_live_linkers + other.no_live_linkers,
            of=self.of if other.of is None else other.of,
        )


# The entity is live: its current status is non-terminal.
live = Where(live=True)


def value(relation: str, *values: ValueClass) -> Where:
    """The entity holds one of the values for a relation, its status or not."""

    if not values:
        raise ValueError(f"a filter requires {relation} to hold no value")

    return Where(values={relation: frozenset(values)})


def no_live_linked(entity_type: str, link: str) -> Where:
    """No live entity of the type points at the entity by the link."""

    return Where(no_live_linkers=(Linker(entity_type, link),))


def of(role: str) -> Where:
    """The entity links to the entity bound to the role, declared earlier."""

    return Where(of=role)


class AnyType(Enum):
    """A role's type left open, so its filter names no type."""

    ANY = auto()


ANY = AnyType.ANY


@dataclass(frozen=True)
class Existing:
    """A role an entity already in the world fills, if its filter passes."""

    # `ANY` on this role only: an entity of any type may fill it.
    entity_type: str | AnyType
    # None binds any entity of the type.
    where: Where | None = None


@dataclass(frozen=True)
class Each:
    """A role every entity already in the world fills, if its filter passes."""

    # Never `ANY`: a step over the role expands to one per entity it binds,
    # and each needs the same type to fit the step.
    entity_type: str | AnyType
    # None binds every entity of the type.
    where: Where | None = None


@dataclass(frozen=True)
class Created:
    """A filter on a role a step creates, for later INIT steps to name."""

    # No type: the role's entity is of the type its INIT makes.
    _: KW_ONLY
    where: Where


type Role = Existing | Each | Created


@dataclass(frozen=True)
class Unchecked:
    """A link's role, its filter left unnamed by the INIT step's command."""

    role: str


def unchecked(role: str) -> Unchecked:
    """The role, its link opting out of naming the role's filter."""

    return Unchecked(role)


FORCE = Then.FORCE
DROP = Then.DROP


def from_value(relation: str) -> FromValue:
    """An ETA's lower bound, read from a `DayOffset` of the step's referent."""

    return FromValue(relation)


# An ETA's bounds in days, either left out with None.
type EtaBounds = tuple[int | FromValue | None, int | None]


@dataclass(frozen=True)
class InitStep:
    """An intent step running an INIT ActionType: it makes an entity."""

    action_type: str
    _: KW_ONLY
    initiator: str
    creates: str
    # Per link of the new entity, the role whose entity it points at,
    # `unchecked` where the command names no filter for it.
    links: Mapping[str, str | Unchecked] = field(default_factory=dict)
    # None states the step by the initiator's default source.
    source: str | None = None
    # The window: the step runs `min` to `max` sessions after the previous
    # step's, and `then` says what becomes of it if it hasn't by the last.
    # None for both runs it in the same session as the previous step.
    after: tuple[int, int] | None = None
    then: Then | None = None
    # Only on a windowed step.
    eta: EtaBounds | None = None

    def __post_init__(self) -> None:
        """Hold the links read-only."""

        freeze_fields(self)

    @property
    def acts_on(self) -> None:
        """No existing role: the step makes its entity."""

        return None

    @property
    def uses(self) -> tuple[str, ...]:
        """The roles its links point at, checked or not."""

        return tuple(self.linked_roles.values())

    @property
    def linked_roles(self) -> Mapping[str, str]:
        """Per link, the role it points at, checked or not."""

        return {
            link: role.role if isinstance(role, Unchecked) else role
            for link, role in self.links.items()
        }

    @property
    def checked_links(self) -> Mapping[str, str]:
        """Per link not opted out of its filter, the role it points at."""

        return {
            link: role
            for link, role in self.links.items()
            if not isinstance(role, Unchecked)
        }


@dataclass(frozen=True)
class MutateStep:
    """An intent step running a MUTATE or TERMINATE on an existing entity."""

    action_type: str
    _: KW_ONLY
    initiator: str
    referent: str
    # The source, window and ETA, as on an `InitStep`.
    source: str | None = None
    after: tuple[int, int] | None = None
    then: Then | None = None
    eta: EtaBounds | None = None

    @property
    def acts_on(self) -> str:
        """The role the step acts on: its referent."""

        return self.referent

    @property
    def uses(self) -> tuple[str, ...]:
        """The role the step reads: its referent."""

        return (self.referent,)


type EventStep = InitStep | MutateStep


@dataclass(frozen=True)
class DisclosureStep:
    """An intent step stating all a role's current values, with no event.

    It names no relations: a READ states every current value, and can
    express nothing else.
    """

    role: str
    _: KW_ONLY
    # Who asks for the READ.
    initiator: str
    source: str
    # The window and ETA, as on an `InitStep`.
    after: tuple[int, int] | None = None
    then: Then | None = None
    eta: EtaBounds | None = None

    @property
    def acts_on(self) -> str:
        """The role the step states."""

        return self.role

    @property
    def uses(self) -> tuple[str, ...]:
        """The role the step reads: the one it states."""

        return (self.role,)


type Step = EventStep | DisclosureStep


@dataclass(frozen=True)
class Alt:
    """One alternative of a `one_of`: steps run together, and a weight."""

    # In order, all in the session the `one_of` runs in.
    steps: tuple[Step, ...]
    # Read by the draw among the alternatives that can run.
    weight: int = 1


@dataclass(frozen=True)
class OneOf:
    """An intent step running exactly one of its alternatives."""

    alternatives: tuple[Alt, ...]
    _: KW_ONLY
    # The window and ETA of the step it stands for, as on an `InitStep`;
    # its alternatives' steps carry none of their own.
    after: tuple[int, int] | None = None
    then: Then | None = None
    eta: EtaBounds | None = None


def one_of(
    alternatives: Iterable[Alt],
    *,
    after: tuple[int, int] | None = None,
    then: Then | None = None,
    eta: EtaBounds | None = None,
) -> OneOf:
    """A step running one of the alternatives, windowed as given."""

    return OneOf(tuple(alternatives), after=after, then=then, eta=eta)


type IntentStep = Step | OneOf


def _created(steps: Iterable[Step]) -> Iterator[str]:
    """The roles the steps create, in order, a role created twice twice."""

    for step in steps:
        if isinstance(step, InitStep):
            yield step.creates


@dataclass(frozen=True)
class Intent:
    """A named errand: roles an entity fills each, and steps over them."""

    name: str
    roles: Mapping[str, Role]
    # In order; a step's number is its place here, a `one_of` one step.
    steps: tuple[IntentStep, ...]

    def __post_init__(self) -> None:
        """Hold the roles read-only."""

        freeze_fields(self)

    def created(self) -> Iterator[str]:
        """The roles its steps create, in order, a role created twice twice."""

        for step in self.steps:
            if not isinstance(step, OneOf):
                yield from _created((step,))
                continue

            # Only one alternative runs, so a role each creates is created
            # once; one created twice in one alternative, twice.
            counts = Counter[str]()
            for alternative in step.alternatives:
                counts |= Counter(_created(alternative.steps))
            yield from counts.elements()

    def every_step(self) -> Iterator[Step]:
        """Its steps in order, each alternative's in place of its `one_of`."""

        for step in self.steps:
            if isinstance(step, OneOf):
                for alternative in step.alternatives:
                    yield from alternative.steps
            else:
                yield step


# The fewest and most live entities of a type a scenario's cap is drawn
# between, both included.
type LiveCapBounds = tuple[int, int]

# The fewest and most days preferred between a session and the next, both
# included.
type IdleRangeBounds = tuple[int, int]


@dataclass(frozen=True)
class Behaviour:
    """What a client of the pack's world does, as errands, and how much."""

    intents: tuple[Intent, ...]
    # Per type, the range its live cap is drawn from. None and a type left
    # out both mean no cap; None says so in writing, for a type any cap
    # would block the world at.
    live_caps: Mapping[str, LiveCapBounds | None] = field(default_factory=dict)
    _: KW_ONLY
    # Only a preference: the dates' bounds come first.
    idle_range: IdleRangeBounds
    # Per entry of the decoy mix, its weight: a recipe by its `RecipeName`,
    # a single INIT by its ActionType's name. An entry left out weighs 0.
    # None loads an empty mix.
    decoy_weights: Mapping[str, float] | None = None
    # The share of the double-disclosure decoy slots that draw a conflict's
    # decoy form, between 0 and 1; the rest draw an agreeing double
    # disclosure. None weighs 0. Read only beside decoy weights.
    conflict_weight: float | None = None

    def __post_init__(self) -> None:
        """Hold the live-cap ranges and decoy weights read-only."""

        freeze_fields(self)


@dataclass(frozen=True)
class Pack:
    """A pack as its author writes it: one block per type, then the rest."""

    types: tuple[TypeBlock, ...]
    values: Values
    dialogue: Dialogue
    wording: Wording
    # The folder the pack's files, such as persona pools, are read from.
    folder: Path
    # None for a pack that declares no errands, such as a test fixture.
    behaviour: Behaviour | None = None

    @property
    def intents(self) -> tuple[Intent, ...]:
        """The pack's errands, none if it has no behaviour block."""

        return () if self.behaviour is None else self.behaviour.intents

    @property
    def live_caps(self) -> Mapping[str, LiveCapBounds | None]:
        """The pack's live-cap ranges, none if it has no behaviour block."""

        return {} if self.behaviour is None else self.behaviour.live_caps

    @property
    def idle_range(self) -> IdleRangeBounds | None:
        """The pack's preferred gap between sessions, none with no behaviour."""

        return None if self.behaviour is None else self.behaviour.idle_range

    @property
    def decoy_weights(self) -> Mapping[str, float] | None:
        """The pack's decoy weights, none with no behaviour or no weights."""

        return None if self.behaviour is None else self.behaviour.decoy_weights

    @property
    def conflict_weight(self) -> float | None:
        """The pack's conflict weight, none with no behaviour or no weight."""

        if self.behaviour is None:
            return None

        return self.behaviour.conflict_weight
