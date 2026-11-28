from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum, auto

from mbench.config import Band
from mbench.core.legality.predicate import Refusal
from mbench.core.records.frozen import freeze_fields
from mbench.core.values.factory import FillRefusal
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


class StepRefusal(StrEnum):
    """Why generation refused a step legality would not judge, a stable code."""

    # Its type already holds as many live entities as the scenario allows.
    LIVE_CAP = auto()
    # The session dates could not meet the constraints with it in the log.
    DATE_INFEASIBLE = auto()


class SkipReason(StrEnum):
    """Why a step was skipped rather than run or refused, a stable code."""

    # It uses a role created only in an alternative that wasn't drawn.
    ROLE_UNBOUND = auto()


type GroupRefusal = Refusal | FillRefusal | StepRefusal


class ArcOutcome(StrEnum):
    """What became of an arc's windowed step."""

    CHOSEN = auto()
    # A `FORCE` step run first at its window's last session, never picked.
    FORCED = auto()
    DROPPED = auto()
    # Every step of its group uses a role the arc never created, as when an
    # earlier `one_of` drew an alternative that doesn't create it.
    SKIPPED = auto()


class SchedulingReason(StrEnum):
    """Why a step was dropped with no dry run refusing it, a stable code."""

    # A `DROP` step still unpicked at the end of its window's last session,
    # its latest dry run there not refused for its dates.
    WINDOW_MISSED = auto()
    # Still pending when the scenario's last session ended.
    SCENARIO_ENDED = auto()


# Why an arc step was dropped or skipped.
type DropReason = GroupRefusal | SchedulingReason | SkipReason


@dataclass(frozen=True)
class ArcStepReport:
    """One windowed step of an arc: whether it ran, when, and if not, why."""

    intent: str
    instance: int
    # The windowed step's number, the first of its step group.
    step: int
    outcome: ArcOutcome
    # Sessions from the previous step group's to the one it ran or was
    # dropped in; None for a step the scenario ended before, or skipped.
    gap: int | None
    # For a dropped step, its dry run's refusal or a `SchedulingReason`; for
    # a skipped one, why it was skipped.
    reason: DropReason | None = None


@dataclass(frozen=True)
class SkippedStep:
    """A step of an arc that never ran, though the steps after it did."""

    intent: str
    instance: int
    # The step's number; for a step inside an alternative, its `one_of`'s.
    step: int
    reason: SkipReason


@dataclass(frozen=True)
class GroupTally:
    """How one step group's dry runs fared over a scenario, and its runs."""

    tried: int = 0
    passed: int = 0
    # Passing runs that fit the session's band, so were on the legal list. A
    # forced run skips the band and the list, so it is never counted here.
    offered: int = 0
    # Times the group runs in the base log, picked or forced; a run that
    # wrote no record leaves nothing there to count.
    ran: int = 0


@dataclass(frozen=True)
class GenerationReport:
    """What generation logs beside the base log and the chooser log."""

    key: ScenarioKey
    sessions: tuple[SessionReport, ...]
    # Per type with a cap, the most live entities the backbone may hold.
    live_caps: Mapping[str, int] = field(default_factory=dict)
    # Per (intent, reason), how many of its starts' dry runs were refused
    # for it. A refused due step is dropped, so `arc_steps` holds it.
    refusals: Mapping[tuple[str, GroupRefusal], int] = field(
        default_factory=dict
    )
    # Every arc step chosen, forced, dropped or skipped, in the order each
    # was settled.
    arc_steps: tuple[ArcStepReport, ...] = ()
    # Every step skipped in an arc, by intent instance, then step.
    skipped_steps: tuple[SkippedStep, ...] = ()
    # Per (intent, step) of a `one_of`, how many of its runs drew among
    # fewer alternatives than it has, one or more refused.
    blocked_one_ofs: Mapping[tuple[str, int], int] = field(default_factory=dict)
    # Per (intent, step) of a step group's first step, how its dry runs fared:
    # what tells a group never legal from one that never fit a band. A group
    # never tried is left out.
    step_groups: Mapping[tuple[str, int], GroupTally] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        """Hold the caps and counts read-only."""

        freeze_fields(self)
