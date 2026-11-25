from collections.abc import Mapping
from dataclasses import dataclass, field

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


@dataclass(frozen=True)
class GenerationReport:
    """What generation logs beside the base log and the chooser log."""

    key: ScenarioKey
    sessions: tuple[SessionReport, ...]
    # Per type with a cap, the most live entities the backbone may hold.
    live_caps: Mapping[str, int] = field(default_factory=dict)
    # Per (intent, reason), how many of its dry runs were refused for it.
    refusals: Mapping[tuple[str, str], int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Hold the caps and refusal counts read-only."""

        freeze_fields(self)
