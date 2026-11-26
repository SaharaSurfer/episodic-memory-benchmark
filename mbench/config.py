import tomllib
from collections.abc import Mapping, Set
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

from mbench.packs.lookup import UnknownPack, check_pack_name


class BadConfig(ValueError):
    """A benchmark config breaks a rule; names the field at fault."""

    def __init__(self, field: str, problem: str) -> None:
        """Hold the dotted name of the field, and state it with the problem."""

        self.field = field
        super().__init__(f"{field}: {problem}")


@dataclass(frozen=True)
class Band:
    """The backbone disclosures a session of one tier ends in: [low, high)."""

    low: int
    high: int


@dataclass(frozen=True)
class Tiers:
    """The length tiers: their bands of disclosures, and each one's share."""

    # Tier k takes sessions whose disclosures end in [edges[k], edges[k+1]).
    edges: tuple[int, ...]
    # Integer shares of the sessions, one per tier: 1, 2, 1 is 25 / 50 / 25.
    mix: tuple[int, ...]

    def __post_init__(self) -> None:
        """Refuse tiers no session could be generated in."""

        if not self.mix or any(share < 1 for share in self.mix):
            raise BadConfig("tiers.mix", "needs one or more positive shares")

        if len(self.edges) != len(self.mix) + 1:
            raise BadConfig(
                "tiers.edges",
                f"needs {len(self.mix) + 1} edges, one more than mix",
            )

        # With no negative edge and every edge above the one before, the
        # short band's upper edge is above zero, so a session can say something.
        if self.edges[0] < 0:
            raise BadConfig("tiers.edges", "a band starts below zero")
        if any(low >= high for low, high in pairwise(self.edges)):
            raise BadConfig("tiers.edges", "not strictly increasing")

    def band(self, tier: int) -> Band:
        """The band of the tier at that position, shortest first."""

        return Band(low=self.edges[tier], high=self.edges[tier + 1])

    def splits(self, num_sessions: int) -> bool:
        """Whether the mix gives each tier a whole number of the sessions."""

        return num_sessions >= 1 and num_sessions % sum(self.mix) == 0


@dataclass(frozen=True)
class Grid:
    """The levels of each axis a batch of scenarios is enumerated over."""

    num_sessions: tuple[int, ...]


@dataclass(frozen=True)
class BenchmarkConfig:
    """The pack, tiers and grid a batch of scenarios is generated from."""

    pack: str
    tiers: Tiers
    grid: Grid

    def __post_init__(self) -> None:
        """Refuse numbers no scenario could be generated from."""

        levels = self.grid.num_sessions
        if not levels:
            raise BadConfig("grid.num_sessions", "needs one or more levels")
        if len(set(levels)) != len(levels):
            raise BadConfig("grid.num_sessions", "a level is repeated")

        if not all(self.tiers.splits(level) for level in levels):
            shares = sum(self.tiers.mix)
            raise BadConfig(
                "grid.num_sessions",
                f"every level must be a positive multiple of {shares}",
            )


def load_config(path: Path) -> BenchmarkConfig:
    """The benchmark config in the TOML file at the path."""

    return parse_config(path.read_text(encoding="utf-8"))


def parse_config(text: str) -> BenchmarkConfig:
    """The benchmark config a TOML text states, checked."""

    document = tomllib.loads(text)
    _only_known(document, "", {"pack", "tiers", "grid"})

    tiers = _table(document, "tiers", {"edges", "mix"})
    grid = _table(document, "grid", {"num_sessions"})

    pack = _pack_name(document, "pack")
    edges = _integers(tiers, "tiers.edges")
    mix = _integers(tiers, "tiers.mix")
    num_sessions = _integers(grid, "grid.num_sessions")

    # Every field is read and typed before Tiers checks its own rules.
    return BenchmarkConfig(
        pack=pack,
        tiers=Tiers(edges=edges, mix=mix),
        grid=Grid(num_sessions=num_sessions),
    )


def _only_known(table: Mapping[str, Any], prefix: str, known: Set[str]) -> None:
    """Refuse the first field the table holds that the config has no use for."""

    strays = sorted(table.keys() - known)
    if strays:
        raise BadConfig(f"{prefix}{strays[0]}", "unknown field")


def _value(table: Mapping[str, Any], field: str) -> Any:
    """The value the dotted field names in its table, refused if missing."""

    name = field.rpartition(".")[2]
    if name not in table:
        raise BadConfig(field, "missing")

    return table[name]


def _table(
    document: Mapping[str, Any], field: str, known: Set[str]
) -> Mapping[str, Any]:
    """A top-level table holding only known fields."""

    value = _value(document, field)
    if not isinstance(value, dict):
        raise BadConfig(field, "must be a table")

    _only_known(value, f"{field}.", known)

    return value


def _text(table: Mapping[str, Any], field: str) -> str:
    """A string field."""

    value = _value(table, field)
    if not isinstance(value, str):
        raise BadConfig(field, "must be a string")

    return value


def _pack_name(table: Mapping[str, Any], field: str) -> str:
    """A string field naming one of the concrete packs."""

    # Checked here, not on the dataclass, so a test can build a config naming
    # a pack of its own that lives outside the packs package.
    name = _text(table, field)

    try:
        check_pack_name(name)
    except UnknownPack as unknown:
        raise BadConfig(field, str(unknown)) from unknown

    return name


def _integers(table: Mapping[str, Any], field: str) -> tuple[int, ...]:
    """A field holding a list of integers."""

    value = _value(table, field)

    # TOML's true and false read as Python bools, which are ints too.
    if not isinstance(value, list) or not all(
        isinstance(item, int) and not isinstance(item, bool) for item in value
    ):
        raise BadConfig(field, "must be a list of integers")

    return tuple(value)
