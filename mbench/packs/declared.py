from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any

from mbench.core.values.protocol import ValueClass
from mbench.core.values.samplers import Sampler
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
    gate: Gate = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True)
class Move:
    """A status action: from which statuses it moves an entity, and to which."""

    name: str
    from_: tuple[ValueClass, ...]
    to: ValueClass
    # Values other relations must hold too, as a MUTATE's gate.
    gate: Gate = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True)
class Init:
    """An INIT of the type, with one recipe for each relation it writes."""

    name: str
    # Per relation, and per link it copies, how the INIT sets it.
    provenance: Mapping[str, Provenance]
    # The status the INIT starts its entity at, none for a type without one.
    entry: ValueClass | None = None
    # The links its command names, each with the gate its endpoint must pass.
    links: Mapping[str, Gate] = field(
        default_factory=lambda: MappingProxyType({})
    )


@dataclass(frozen=True)
class TypeBlock:
    """One entity type with everything that writes it."""

    name: str
    relations: Mapping[str, Rel]
    # The relations that name an entity in words, in the order said.
    anchor: tuple[str, ...] = ()
    nameable: bool = False
    # Per link, the types it may point at.
    links: Mapping[str, frozenset[str]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    # The relation holding the status, which only the moves extend.
    status: str | None = None
    status_moves: tuple[Move, ...] = ()
    inits: tuple[Init, ...] = ()


@dataclass(frozen=True)
class Values:
    """The samplers and pools a pack draws its values from."""

    # First values per (INIT, relation), drawn in this order.
    init_samplers: Mapping[tuple[str, str], Sampler[Any]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    # Next values per (entity type, relation).
    step_samplers: Mapping[tuple[str, str], Sampler[Any]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    pools: Mapping[str, Pool[Any]] = field(
        default_factory=lambda: MappingProxyType({})
    )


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


@dataclass(frozen=True)
class Pack:
    """A pack as its author writes it: one block per type, then the rest."""

    types: tuple[TypeBlock, ...]
    values: Values
    dialogue: Dialogue
    # The folder the pack's files, such as persona pools, are read from.
    folder: Path
