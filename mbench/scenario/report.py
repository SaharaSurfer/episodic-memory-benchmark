from dataclasses import dataclass

from mbench.config import Band
from mbench.scenario.key import ScenarioKey


@dataclass(frozen=True)
class SessionReport:
    """One session as generation planned it: its tier and target band."""

    index: int
    tier: int
    band: Band


@dataclass(frozen=True)
class GenerationReport:
    """What generation logs beside the base log and the chooser log."""

    key: ScenarioKey
    sessions: tuple[SessionReport, ...]
