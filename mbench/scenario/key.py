from dataclasses import dataclass


@dataclass(frozen=True)
class ScenarioKey:
    """What decides a scenario's history: its seed and number of sessions."""

    seed: int
    num_sessions: int
