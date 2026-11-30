import random
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any

from mbench.challenge._merge import SlotPoint
from mbench.challenge._partial_log import DryRun, Refused, refused_by_predicate
from mbench.challenge._recorder import Recorder
from mbench.challenge._refusals import PlacementRefusal
from mbench.challenge._tries import retried
from mbench.core.legality.predicate import Refusal
from mbench.core.records.commands import InitCommand
from mbench.core.records.ids import NodeId
from mbench.core.regeneration_log import Level
from mbench.core.values.factory import FillRefusal
from mbench.packs.spec import LoadedInitStep


@dataclass(frozen=True)
class Kept[T]:
    """A point that took the step: the run to keep, and what it placed."""

    # A fork of the run the point was tried on, when the kind went on past
    # the step on a copy of its own.
    run: DryRun
    value: T


@dataclass(frozen=True)
class Unplaced:
    """A step no slot point took, and why each point refused it."""

    refused: tuple[PlacementRefusal, ...]


class Skipped(Enum):
    """A point no check saw: the step had nothing to draw there."""

    SKIPPED = auto()


@dataclass(frozen=True)
class Stopped[W]:
    """A point that ends the walk at once, for the kind's own reason."""

    why: W


# What a kind's function makes of one slot point.
type Tried[T, W] = Kept[T] | Refused | Unplaced | Skipped | Stopped[W]


class SessionLevel:
    """One placement's walks over slot points, and each refusal they met."""

    def __init__(self) -> None:
        """Open with nothing refused."""

        self._refused: list[PlacementRefusal] = []

    @property
    def refused(self) -> tuple[PlacementRefusal, ...]:
        """Every refusal so far, in the order met."""

        return tuple(self._refused)

    def refuse(self, reason: PlacementRefusal) -> None:
        """A refusal met outside any walk, such as a window allowing none."""

        self._refused.append(reason)

    def walk[T, W](
        self,
        points: Iterable[SlotPoint],
        opener: Callable[[], DryRun],
        at: Callable[[SlotPoint, DryRun], Tried[T, W]],
    ) -> Kept[T] | Stopped[W] | None:
        """The first point kept or stopping, each on a run of its own."""

        # The points are read lazily, so a kind drawing from their stream
        # at a point draws between one session's shuffle and the next.
        for point in points:
            tried = at(point, opener())
            if isinstance(tried, Kept | Stopped):
                return tried
            if isinstance(tried, Refused):
                self._refused.append(tried.reason)
            elif isinstance(tried, Unplaced):
                self._refused.extend(tried.refused)

        return None

    def settle(
        self, recorder: Recorder, outcome: Kept[Any] | Stopped[Any] | None
    ) -> None:
        """Record each refusal once, and the placement's retries."""

        for reason in self._refused:
            recorder.placement_refused(reason)

        # Each try is either refused or kept, so a placement with no refusal
        # that neither kept nor stopped reached no check.
        if outcome is None and not self._refused:
            recorder.placement_refused(PlacementRefusal.NO_LEGAL_SESSION)

        retried(
            recorder,
            Level.SESSION,
            self._refused,
            placed=isinstance(outcome, Kept),
        )


def triaged[T](filled: T | Refusal | FillRefusal) -> T | Refused | Skipped:
    """A fill's command or value, or how its refusal counts at the point."""

    # Only an empty exclusion list is a check's refusal; any other failed
    # fill drew nothing a check could see.
    if filled is FillRefusal.EXCLUSION_LIST_EMPTY:
        return Refused(PlacementRefusal.EXCLUSION_LIST_EMPTY)
    if isinstance(filled, FillRefusal):
        return Skipped.SKIPPED
    if isinstance(filled, Refusal):
        return refused_by_predicate(filled)

    return filled


def init_command(
    step: LoadedInitStep, point: SlotPoint, roles: Mapping[str, NodeId]
) -> InitCommand:
    """The step's INIT at the point, unfilled, linked to the roles' entities."""

    return InitCommand(
        point.session,
        step.initiator,
        step.action_type,
        writes={},
        source=step.source,
        links={link: roles[role] for link, role in step.links.items()},
        filters=step.filters,
    )


def shuffled_points(
    groups: Mapping[int, tuple[int, ...]],
    sessions: Sequence[int],
    stream: random.Random,
) -> Iterator[SlotPoint]:
    """Every boundary of the sessions, sessions and boundaries shuffled."""

    # A session with no boundary listed offers only its start.
    shuffled = list(sessions)
    stream.shuffle(shuffled)

    # Sessions in shuffled order; within one, its boundaries in shuffled
    # order, so the first legal one is drawn uniformly among the legal.
    for session in shuffled:
        points = [
            SlotPoint(session, after) for after in groups.get(session, (-1,))
        ]
        stream.shuffle(points)
        yield from points
