from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class DateConstraint:
    """Bounds in days on the later session's date minus the earlier's."""

    earlier: int
    later: int
    lower: int
    upper: int | None = None


type _Edge = tuple[int, int, int]


def feasible(num_sessions: int, constraints: Iterable[DateConstraint]) -> bool:
    """Whether sessions 1 to num_sessions can be dated to meet every bound."""

    edges = [
        edge
        for constraint in constraints
        for edge in _edges(num_sessions, constraint)
    ]

    # Bellman-Ford from a virtual source with a zero edge to every session,
    # which starting every distance at zero stands for. The bounds can be met
    # iff the distance graph has no negative cycle. With none, the distances
    # settle within one pass per session, so a pass more that still relaxes
    # an edge has found a cycle.
    distance = [0] * (num_sessions + 1)
    for _ in range(num_sessions + 1):
        relaxed = False
        for start, end, weight in edges:
            if distance[start] + weight < distance[end]:
                distance[end] = distance[start] + weight
                relaxed = True
        if not relaxed:
            return True

    return False


def _edges(num_sessions: int, constraint: DateConstraint) -> list[_Edge]:
    """One constraint's edges, raising if its sessions are out of order."""

    earlier, later = constraint.earlier, constraint.later
    if not 1 <= earlier <= later <= num_sessions:
        raise ValueError(
            f"sessions {earlier} and {later} are not an ordered pair "
            f"among sessions 1 to {num_sessions}"
        )

    # later - earlier >= lower is earlier - later <= -lower.
    edges = [(later, earlier, -constraint.lower)]
    if constraint.upper is not None:
        edges.append((earlier, later, constraint.upper))

    return edges
