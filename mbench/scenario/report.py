from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum, auto

from mbench.config import Band
from mbench.core.records.frozen import freeze_fields
from mbench.scenario.key import ScenarioKey


@dataclass(frozen=True)
class SessionReport:
    """One session: its tier and target band, and how much it said."""

    index: int
    tier: int
    band: Band
    # The backbone disclosures the session holds.
    length: int
    # How far below its band's lower edge the session ended; 0 if it got there.
    shortfall: int
    # How far forced steps pushed it past the most its band holds; 0 if not.
    forced_overshoot: int


class ArcOutcome(StrEnum):
    """What became of an arc's windowed step."""

    CHOSEN = auto()
    # A `FORCE` step run first at its window's last session, never picked.
    FORCED = auto()
    DROPPED = auto()


class SchedulingReason(StrEnum):
    """Why a step was dropped with no dry run refusing it, a stable code."""

    # A `DROP` step still unpicked at the end of its window's last session.
    WINDOW_MISSED = auto()
    # Still pending when the scenario's last session ended.
    SCENARIO_ENDED = auto()


@dataclass(frozen=True)
class ArcStepReport:
    """One windowed step of an arc: whether it ran, when, and if not, why."""

    intent: str
    instance: int
    # The windowed step's number, the first of its step group.
    step: int
    outcome: ArcOutcome
    # Sessions from the previous step group's to the one it ran or was
    # dropped in; None for a step the scenario ended before.
    gap: int | None
    # For a dropped step, its dry run's refusal or a `SchedulingReason`.
    reason: str | None = None


@dataclass(frozen=True)
class GenerationReport:
    """What generation logs beside the base log and the chooser log."""

    key: ScenarioKey
    sessions: tuple[SessionReport, ...]
    # Per type with a cap, the most live entities the backbone may hold.
    live_caps: Mapping[str, int] = field(default_factory=dict)
    # Per (intent, reason), how many of its starts' dry runs were refused
    # for it. A refused due step is dropped, so `arc_steps` holds it.
    refusals: Mapping[tuple[str, str], int] = field(default_factory=dict)
    # Every arc step chosen or dropped, in the order each was settled.
    arc_steps: tuple[ArcStepReport, ...] = ()

    def __post_init__(self) -> None:
        """Hold the caps and refusal counts read-only."""

        freeze_fields(self)
