import dataclasses
import datetime
import math
import re
import tomllib
from collections.abc import Callable, Mapping, Sequence, Set
from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise, product
from pathlib import Path
from typing import Any

from mbench.challenge.spec import (
    KNOWN_HOPS,
    KNOWN_VERSIONS,
    ChallengeSpec,
    Mode,
    Status,
    slots_needed,
)
from mbench.core.records.frozen import freeze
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


# The axes of a cell, in the order a cell is written.
CELL_AXES = ("num_sessions", "versions", "mode", "lures", "status", "hops")

# A level written as a whole number, read by its value.
_WHOLE_NUMBER = re.compile(r"[0-9]+")


class UnknownLevel(Exception):
    """A level named that its axis lacks; holds the levels the axis has."""

    def __init__(self, axis: str, said: str, levels: Sequence[object]) -> None:
        """Hold the axis, the text and the axis's levels, and state them."""

        self.axis = axis
        self.said = said
        self.levels = levels
        listed = ", ".join(str(level) for level in levels)
        super().__init__(f"{axis} needs one of the levels {listed}: {said!r}")


@dataclass(frozen=True)
class Cell:
    """One combination of the grid's axis levels."""

    num_sessions: int
    # Written at the cell's level, so a cell's form is its levels by axis.
    spec: ChallengeSpec = dataclasses.field(metadata={"inline": True})

    def level(self, axis: str) -> object:
        """The cell's level on the axis."""

        if axis == "num_sessions":
            return self.num_sessions

        return getattr(self.spec, axis)


@dataclass(frozen=True)
class Grid:
    """The levels of each axis tasks are enumerated over, and tasks per cell."""

    num_sessions: tuple[int, ...]
    versions: tuple[int, ...]
    mode: tuple[Mode, ...]
    lures: tuple[int, ...]
    status: tuple[Status, ...]
    hops: tuple[int, ...]
    # The multiplier: how many tasks each cell gets in a run.
    m: int

    def __post_init__(self) -> None:
        """Refuse an axis no cell could be enumerated from, and m below 1."""

        for name, levels in self.levels().items():
            field = f"grid.{name}"
            if not levels:
                raise BadConfig(field, "needs one or more levels")
            if len(set(levels)) != len(levels):
                raise BadConfig(field, "a level is repeated")

        # Listed ascending, the first level a cell takes by default is the
        # smallest, the scenario the viewer opens on.
        if any(low >= high for low, high in pairwise(self.num_sessions)):
            raise BadConfig("grid.num_sessions", "not strictly increasing")

        # num_sessions is checked against the tiers by the config, and the
        # enumerations' levels are known by their type.
        _known_levels(
            "grid.versions", self.versions, KNOWN_VERSIONS.__contains__
        )
        _known_levels("grid.lures", self.lures, lambda level: level >= 0)
        _known_levels("grid.hops", self.hops, KNOWN_HOPS.__contains__)

        if self.m < 1:
            raise BadConfig("grid.m", "needs 1 or more tasks per cell")

    def cells(self) -> tuple[Cell, ...]:
        """Every combination of levels once: axes and levels in listed order."""

        rows = product(
            self.num_sessions,
            self.versions,
            self.mode,
            self.lures,
            self.status,
            self.hops,
        )

        return tuple(
            Cell(
                num_sessions, ChallengeSpec(versions, mode, lures, status, hops)
            )
            for num_sessions, versions, mode, lures, status, hops in rows
        )

    def cell(self, named: Mapping[str, str]) -> Cell:
        """The cell at the levels named by axis; the rest at their first."""

        # A name that is no axis is the caller's own, so it is passed over.
        levels: dict[str, Any] = {
            axis: held[0]
            if axis not in named
            else _level(axis, held, named[axis])
            for axis, held in self.levels().items()
        }
        num_sessions = levels.pop("num_sessions")

        return Cell(num_sessions, ChallengeSpec(**levels))

    def levels(self) -> dict[str, tuple[object, ...]]:
        """Each axis's levels, in the order of a cell's axes."""

        return {axis: getattr(self, axis) for axis in CELL_AXES}


def _level(axis: str, levels: Sequence[object], said: str) -> object:
    """The axis's level the text names; refused if the axis doesn't hold it."""

    # A number is read by its value, so "08" names the level 8; a mode or a
    # status by its name, as the config spells it.
    text = str(int(said)) if _WHOLE_NUMBER.fullmatch(said) else said
    for level in levels:
        if str(level) == text:
            return level

    raise UnknownLevel(axis, said, levels)


def _known_levels(
    field: str, levels: Sequence[int], known: Callable[[int], bool]
) -> None:
    """Refuse the first level the test says no cell can be built at."""

    for level in levels:
        if not known(level):
            raise BadConfig(field, f"unknown level {level}")


@dataclass(frozen=True)
class DateRange:
    """The calendar dates from earliest to latest, both included."""

    earliest: datetime.date
    latest: datetime.date

    def __post_init__(self) -> None:
        """Refuse a range holding no date."""

        if self.latest < self.earliest:
            raise BadConfig("challenge.first_date", "ends before it starts")


@dataclass(frozen=True)
class CueWeights:
    """How a dated cue's form is drawn among those that name its session."""

    # Each form's weight in the draw among those that name the session. A
    # form weighing 0 is drawn only when every such form does, or, for the
    # exact date, by its share.
    event: float
    coarse: float
    exact: float
    # The least chance of the exact date, where it names the session: its
    # weight's share is raised to it where short, so every dated position
    # keeps that share of exact cues whatever else names its session.
    exact_share: float

    def __post_init__(self) -> None:
        """Refuse a weight below zero or past every number, and a bad share."""

        for field, weight in self.weights().items():
            # Written so that NaN, which compares false to everything, fails.
            if not (math.isfinite(weight) and weight >= 0):
                raise BadConfig(field, "needs a finite weight of 0 or more")

        if not 0 <= self.exact_share <= 1:
            raise BadConfig(
                "challenge.exact_cue_share", "needs a share from 0 to 1"
            )

    def weights(self) -> dict[str, float]:
        """Each form's weight by its dotted field name."""

        return {
            "challenge.event_cue_weight": self.event,
            "challenge.coarse_cue_weight": self.coarse,
            "challenge.exact_cue_weight": self.exact,
        }


@dataclass(frozen=True)
class ChallengeNumbers:
    """The numbers challenge construction reads."""

    # The dates a challenge's first session is drawn among.
    first_date: DateRange
    # The most backbones the task builder draws for one task before it
    # reports the task unfilled.
    backbone_draws: int
    # The budget every task gets, per kind of slot, whatever its cell: an
    # update (a MUTATE and its disclosure), an INIT (with its disclosures),
    # and a double disclosure (a MUTATE disclosed by two sources).
    update_slots: int
    init_slots: int
    double_disclosure_slots: int
    # The most near edits of the named entity's anchor a lure tries before
    # it fails, and its target with it.
    near_edits: int
    # The most far holders a hops 1 lure tries, each replacing one that
    # failed, before it takes a fresh holder instead.
    far_holders: int
    # The most far bindings a decoy tries, each replacing one that failed,
    # before its slot is left empty: a decoy never fails its target.
    decoy_bindings: int
    # How many structural links from the named entity's path or a
    # lookalike's an entity must be for a decoy to touch it.
    decoy_radius: int
    # The chance each injected lure gets one more write on the asked
    # relation, the same in every cell, so its chain says nothing of the cell.
    lure_update_probability: float
    # How many times a lure whose update finds no point is built anew before
    # it fails its target.
    lure_rebuilds: int
    # How many times a target whose placement fails is placed anew, each
    # with fresh draws, before the next candidate is drawn.
    restarts: int
    cue_weights: CueWeights

    def __post_init__(self) -> None:
        """Refuse a cap of no backbone or no edit, and a negative count."""

        if self.backbone_draws < 1:
            raise BadConfig("challenge.backbone_draws", "needs 1 or more draws")
        if self.near_edits < 1:
            raise BadConfig("challenge.near_edits", "needs 1 or more edits")
        # Written so that NaN, which compares false to everything, fails.
        if not 0 <= self.lure_update_probability <= 1:
            raise BadConfig(
                "challenge.lure_update_probability",
                "needs a probability from 0 to 1",
            )
        if self.far_holders < 0:
            raise BadConfig("challenge.far_holders", "needs 0 or more holders")
        if self.decoy_radius < 0:
            raise BadConfig("challenge.decoy_radius", "needs 0 or more hops")
        if self.decoy_bindings < 0:
            raise BadConfig(
                "challenge.decoy_bindings", "needs 0 or more bindings"
            )
        if self.lure_rebuilds < 0:
            raise BadConfig(
                "challenge.lure_rebuilds", "needs 0 or more rebuilds"
            )
        if self.restarts < 0:
            raise BadConfig("challenge.restarts", "needs 0 or more restarts")

        for field, slots in self.slots().items():
            if slots < 0:
                raise BadConfig(field, "needs 0 or more slots")

    def slots(self) -> dict[str, int]:
        """Each kind's slot count by its dotted field name."""

        return {
            "challenge.update_slots": self.update_slots,
            "challenge.init_slots": self.init_slots,
            "challenge.double_disclosure_slots": self.double_disclosure_slots,
        }


@dataclass(frozen=True)
class ContextTexts:
    """The fixed texts a Subject's context holds besides the task's own."""

    # Put before the graph twin's first block: how to read the blocks.
    format_note: str

    def __post_init__(self) -> None:
        """Refuse a text that says nothing."""

        if not self.format_note.strip():
            raise BadConfig("texts.format_note", "needs some text")


# A value a request's sampling can send: TOML's numbers and strings.
type SamplingValue = int | float | str


@dataclass(frozen=True)
class BrokerSettings:
    """What generates the dialogue, and the counts that shape and bound it."""

    # One model for every speaker, so no speaker of a pack is named here.
    model: str
    # The one provider every call is served by, never a fallback.
    provider: str
    # The values sent with each call, by the provider's names for them; none
    # leaves every one at the endpoint's default. Read-only once built.
    sampling: Mapping[str, SamplingValue]
    # The most disclosures one turn states, riders aside.
    disclosures_per_turn: int
    # The hard-checked attempts a turn gets after its first, before its
    # session is rendered again from the first turn.
    turn_regenerations: int
    # How many times a session is rendered again before its task fails.
    session_rerenders: int
    # The retries a turn gets for how it reads, outside the caps above.
    soft_retries: int

    def __post_init__(self) -> None:
        """Refuse an empty name, an unsendable value and a count too low."""

        for field, name in (
            ("broker.model", self.model),
            ("broker.provider", self.provider),
        ):
            if not name.strip():
                raise BadConfig(field, "needs some text")

        # Keys aren't checked: which ones a provider takes is its knowledge.
        for key, value in self.sampling.items():
            field = f"broker.sampling.{key}"
            if not _is_sampling_value(value):
                raise BadConfig(field, "must be a number or a string")
            if isinstance(value, float) and not math.isfinite(value):
                raise BadConfig(field, "needs a finite number")

        if self.disclosures_per_turn < 1:
            raise BadConfig(
                "broker.disclosures_per_turn", "needs 1 or more disclosures"
            )
        if self.turn_regenerations < 0:
            raise BadConfig(
                "broker.turn_regenerations", "needs 0 or more regenerations"
            )
        if self.session_rerenders < 0:
            raise BadConfig(
                "broker.session_rerenders", "needs 0 or more re-renders"
            )
        if self.soft_retries < 0:
            raise BadConfig("broker.soft_retries", "needs 0 or more retries")

        # A copy, so the caller's dict can't change what the config says.
        object.__setattr__(self, "sampling", freeze(self.sampling))

    def __hash__(self) -> int:
        """A hash over the values, as a read-only view of a dict has none."""

        # The config held every field hashable before the broker came in.
        sampling = frozenset(self.sampling.items())
        return hash(
            (
                self.model,
                self.provider,
                sampling,
                self.disclosures_per_turn,
                self.turn_regenerations,
                self.session_rerenders,
                self.soft_retries,
            )
        )

    def __reduce__(self) -> tuple[object, ...]:
        """Rebuild from a plain dict, as a read-only view can't be pickled."""

        # Worker processes are handed the config, so it crosses a pickle.
        return (
            BrokerSettings,
            (
                self.model,
                self.provider,
                dict(self.sampling),
                self.disclosures_per_turn,
                self.turn_regenerations,
                self.session_rerenders,
                self.soft_retries,
            ),
        )


@dataclass(frozen=True)
class BenchmarkConfig:
    """The pack, tiers, grid, numbers, texts and broker of a batch."""

    pack: str
    tiers: Tiers
    grid: Grid
    challenge: ChallengeNumbers
    texts: ContextTexts
    broker: BrokerSettings

    def __post_init__(self) -> None:
        """Refuse numbers no scenario could be generated from."""

        levels = self.grid.num_sessions
        if not all(self.tiers.splits(level) for level in levels):
            shares = sum(self.tiers.mix)
            raise BadConfig(
                "grid.num_sessions",
                f"every level must be a positive multiple of {shares}",
            )

        needed = [slots_needed(cell.spec) for cell in self.grid.cells()]
        for field, slots in self.challenge.slots().items():
            least = max(need[field] for need in needed)
            if slots < least:
                raise BadConfig(
                    field, f"the grid's cells need {least} or more slots"
                )


def load_config(path: Path) -> BenchmarkConfig:
    """The benchmark config in the TOML file at the path."""

    return parse_config(path.read_text(encoding="utf-8"))


def parse_config(text: str) -> BenchmarkConfig:
    """The benchmark config a TOML text states, checked."""

    document = tomllib.loads(text)
    _only_known(
        document, "", {"pack", "tiers", "grid", "challenge", "texts", "broker"}
    )

    tiers = _table(document, "tiers", {"edges", "mix"})
    grid = _table(
        document,
        "grid",
        {"num_sessions", "versions", "mode", "lures", "status", "hops", "m"},
    )
    challenge = _table(
        document,
        "challenge",
        {
            "first_date",
            "backbone_draws",
            "update_slots",
            "init_slots",
            "double_disclosure_slots",
            "near_edits",
            "far_holders",
            "decoy_bindings",
            "decoy_radius",
            "lure_update_probability",
            "lure_rebuilds",
            "restarts",
            "event_cue_weight",
            "coarse_cue_weight",
            "exact_cue_weight",
            "exact_cue_share",
        },
    )
    texts = _table(document, "texts", {"format_note"})
    broker = _table(
        document,
        "broker",
        {
            "model",
            "provider",
            "sampling",
            "disclosures_per_turn",
            "turn_regenerations",
            "session_rerenders",
            "soft_retries",
        },
    )

    pack = _pack_name(document, "pack")
    edges = _integers(tiers, "tiers.edges")
    mix = _integers(tiers, "tiers.mix")
    num_sessions = _integers(grid, "grid.num_sessions")
    versions = _integers(grid, "grid.versions")
    mode = _members(grid, "grid.mode", Mode)
    lures = _integers(grid, "grid.lures")
    status = _members(grid, "grid.status", Status)
    hops = _integers(grid, "grid.hops")
    m = _integer(grid, "grid.m")
    first_date = _dates(challenge, "challenge.first_date")
    backbone_draws = _integer(challenge, "challenge.backbone_draws")
    update_slots = _integer(challenge, "challenge.update_slots")
    init_slots = _integer(challenge, "challenge.init_slots")
    double_disclosure_slots = _integer(
        challenge, "challenge.double_disclosure_slots"
    )
    near_edits = _integer(challenge, "challenge.near_edits")
    far_holders = _integer(challenge, "challenge.far_holders")
    decoy_bindings = _integer(challenge, "challenge.decoy_bindings")
    decoy_radius = _integer(challenge, "challenge.decoy_radius")
    lure_update_probability = _number(
        challenge, "challenge.lure_update_probability"
    )
    lure_rebuilds = _integer(challenge, "challenge.lure_rebuilds")
    restarts = _integer(challenge, "challenge.restarts")
    event_cue_weight = _number(challenge, "challenge.event_cue_weight")
    coarse_cue_weight = _number(challenge, "challenge.coarse_cue_weight")
    exact_cue_weight = _number(challenge, "challenge.exact_cue_weight")
    exact_cue_share = _number(challenge, "challenge.exact_cue_share")
    format_note = _text(texts, "texts.format_note")
    model = _text(broker, "broker.model")
    provider = _text(broker, "broker.provider")
    sampling = _inline_table(broker, "broker.sampling")
    disclosures_per_turn = _integer(broker, "broker.disclosures_per_turn")
    turn_regenerations = _integer(broker, "broker.turn_regenerations")
    session_rerenders = _integer(broker, "broker.session_rerenders")
    soft_retries = _integer(broker, "broker.soft_retries")

    # Every field is read and typed before Tiers and Grid check their rules.
    return BenchmarkConfig(
        pack=pack,
        tiers=Tiers(edges=edges, mix=mix),
        grid=Grid(
            num_sessions=num_sessions,
            versions=versions,
            mode=mode,
            lures=lures,
            status=status,
            hops=hops,
            m=m,
        ),
        challenge=ChallengeNumbers(
            first_date=DateRange(*first_date),
            backbone_draws=backbone_draws,
            update_slots=update_slots,
            init_slots=init_slots,
            double_disclosure_slots=double_disclosure_slots,
            near_edits=near_edits,
            far_holders=far_holders,
            decoy_bindings=decoy_bindings,
            decoy_radius=decoy_radius,
            lure_update_probability=lure_update_probability,
            lure_rebuilds=lure_rebuilds,
            restarts=restarts,
            cue_weights=CueWeights(
                event=event_cue_weight,
                coarse=coarse_cue_weight,
                exact=exact_cue_weight,
                exact_share=exact_cue_share,
            ),
        ),
        texts=ContextTexts(format_note=format_note),
        broker=BrokerSettings(
            model=model,
            provider=provider,
            sampling=sampling,
            disclosures_per_turn=disclosures_per_turn,
            turn_regenerations=turn_regenerations,
            session_rerenders=session_rerenders,
            soft_retries=soft_retries,
        ),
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

    value = _inline_table(document, field)
    _only_known(value, f"{field}.", known)

    return value


def _inline_table(table: Mapping[str, Any], field: str) -> Mapping[str, Any]:
    """A field holding a table, its values checked by whoever reads it."""

    value = _value(table, field)
    if not isinstance(value, dict):
        raise BadConfig(field, "must be a table")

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

    if not isinstance(value, list) or not all(map(_is_integer, value)):
        raise BadConfig(field, "must be a list of integers")

    return tuple(value)


def _integer(table: Mapping[str, Any], field: str) -> int:
    """A field holding one integer."""

    value = _value(table, field)
    if not _is_integer(value):
        raise BadConfig(field, "must be an integer")

    return int(value)


def _number(table: Mapping[str, Any], field: str) -> float:
    """A field holding one number, an integer or a float."""

    value = _value(table, field)
    if not (_is_integer(value) or isinstance(value, float)):
        raise BadConfig(field, "must be a number")

    return float(value)


def _dates(
    table: Mapping[str, Any], field: str
) -> tuple[datetime.date, datetime.date]:
    """A field holding two calendar dates."""

    value = _value(table, field)

    if (
        not isinstance(value, list)
        or len(value) != 2
        or not all(map(_is_date, value))
    ):
        raise BadConfig(field, "must be a list of two dates")

    earliest, latest = value
    return earliest, latest


def _is_date(value: object) -> bool:
    """Whether a TOML value is a date with no time of day."""

    # TOML's date-times read as Python datetimes, which are dates too.
    return isinstance(value, datetime.date) and not isinstance(
        value, datetime.datetime
    )


def _is_sampling_value(value: object) -> bool:
    """Whether a TOML value is a number or a string, one a request can send."""

    return _is_integer(value) or isinstance(value, (float, str))


def _is_integer(value: object) -> bool:
    """Whether a TOML value is an integer."""

    # TOML's true and false read as Python bools, which are ints too.
    return isinstance(value, int) and not isinstance(value, bool)


def _members[E: StrEnum](
    table: Mapping[str, Any], field: str, enumeration: type[E]
) -> tuple[E, ...]:
    """A field holding a list of an enumeration's values, by their names."""

    value = _value(table, field)
    if not isinstance(value, list) or not all(
        isinstance(v, str) for v in value
    ):
        raise BadConfig(field, "must be a list of strings")

    members: list[E] = []
    for name in value:
        try:
            members.append(enumeration(name))
        except ValueError:
            raise BadConfig(field, f"unknown level {name!r}") from None

    return tuple(members)
