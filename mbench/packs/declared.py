from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from enum import Enum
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
    Gate,
    Pool,
    Source,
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
    # Read by questions, not by the core.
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
        # loader derives on every pack that loads.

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

    PER_SCENARIO = "per scenario"
    PER_SESSION = "per session"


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


class Direction(Enum):
    """Which way a question's hop walks a link."""

    # From the type declaring the link to the type it points at.
    FORWARD = "forward"
    # From the type pointed at back to the type declaring the link.
    BACKWARD = "backward"


@dataclass(frozen=True)
class Wording:
    """The phrases that put the pack's facts into words."""

    # Per ActionType, a verb phrase around the `{referent}` it acted on.
    verbs: Mapping[str, str]
    # Per (entity type, askable relation), naming the value of `{holder}`.
    noun_phrases: Mapping[tuple[str, str], str]
    # Per entity type, a template naming an entity by its `{anchor part}`s.
    mentions: Mapping[str, str]
    # Per entity type, how a question's hop names it.
    type_nouns: Mapping[str, str]
    # Per actor, how a question names it.
    actor_nouns: Mapping[str, str]
    # Per (link, direction), a phrase for where the core's own hop phrase
    # reads badly.
    hops: Mapping[tuple[str, Direction], str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Hold every phrase table read-only."""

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
