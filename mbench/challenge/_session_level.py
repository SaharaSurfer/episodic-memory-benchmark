import random
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from mbench.challenge._ladder import Kept, Skipped, Stopped, settled
from mbench.challenge._merge import SlotPoint
from mbench.challenge._mirrored import Mirrored, allowed_sessions
from mbench.challenge._partial_log import (
    DryRun,
    PartialMergedLog,
    Refused,
    refused_by_predicate,
)
from mbench.challenge._recorder import Recorder
from mbench.challenge._refusals import PlacementRefusal
from mbench.challenge._streams import Streams
from mbench.core.legality.predicate import Refusal
from mbench.core.records.commands import InitCommand
from mbench.core.records.ids import NodeId
from mbench.core.regeneration_log import Level
from mbench.core.values.factory import FillRefusal
from mbench.packs.spec import LoadedInitStep, LoadedPack


@dataclass(frozen=True)
class Unplaced:
    """A step no slot point took, and why each point refused it."""

    refused: tuple[PlacementRefusal, ...]


# What a placement's function makes of one slot point.
type Tried[T, W] = Kept[T] | Refused | Unplaced | Skipped | Stopped[W]


# A placement's function, trying one slot point on the run opened for it.
type _At[T, W] = Callable[[SlotPoint, DryRun], Tried[T, W]]


class SessionLevel:
    """One placement's walks over slot points, and each refusal they met."""

    def __init__(
        self,
        groups: Mapping[int, tuple[int, ...]],
        stream: random.Random,
        opener: Callable[[], DryRun],
        *,
        partial: PartialMergedLog | None = None,
    ) -> None:
        """Open with nothing refused, walking the groups' boundaries."""

        # Only a level built on a partial settles, keeping its placement's
        # run there: a tail walks on a fork its caller settles.
        self._groups = groups
        self._stream = stream
        self._opener = opener
        self._partial = partial
        self._refused: list[PlacementRefusal] = []

    @classmethod
    def on(cls, partial: PartialMergedLog, streams: Streams) -> "SessionLevel":
        """A placement's level on the partial, shuffled off the streams."""

        return cls(
            partial.boundaries,
            streams.sampler,
            partial.dry_run,
            partial=partial,
        )

    @property
    def refused(self) -> tuple[PlacementRefusal, ...]:
        """Every refusal so far, in the order met."""

        return tuple(self._refused)

    def walk[T, W](
        self, sessions: Sequence[int], at: _At[T, W]
    ) -> Kept[T] | Stopped[W] | None:
        """The first point kept or stopping, each on a run of its own."""

        # The points are read lazily, so a placement drawing from their
        # stream at a point draws between one session's shuffle and the next.
        for point in shuffled_points(self._groups, sessions, self._stream):
            tried = at(point, self._opener())
            if isinstance(tried, Kept | Stopped):
                return tried
            if isinstance(tried, Refused):
                self._refused.append(tried.reason)
            elif isinstance(tried, Unplaced):
                self._refused.extend(tried.refused)

        return None

    def walk_steps[T, W](
        self,
        steps: Iterable[Mirrored],
        pack: LoadedPack,
        sessions: Sequence[int],
        writes: Sequence[int],
        at: Callable[[Mirrored], _At[T, W]],
    ) -> Kept[T] | Stopped[W] | None:
        """The first step kept or stopping, each over the sessions it allows."""

        # The step first, then only the sessions its window allows, given
        # the session of each write on its entity. A step allowing none, or
        # refused at each point it allows, is dropped and the next drawn.
        for mirrored in steps:
            allowed = allowed_sessions(pack, mirrored[0], sessions, writes)
            if not allowed:
                self._refused.append(PlacementRefusal.NO_LEGAL_SESSION)
                continue

            walked = self.walk(allowed, at(mirrored))
            if walked is not None:
                return walked

        return None

    def settle(
        self, recorder: Recorder, outcome: Kept[Any] | Stopped[Any] | None
    ) -> None:
        """Keep a kept run, and record each refusal once and the retries."""

        assert self._partial is not None, "only a level on a partial settles"
        if isinstance(outcome, Kept):
            self._partial.keep(outcome.run)

        for reason in self._refused:
            recorder.placement_refused(reason)

        # Each try is either refused or kept, so a placement with no refusal
        # that neither kept nor stopped reached no check.
        if outcome is None and not self._refused:
            recorder.placement_refused(PlacementRefusal.NO_LEGAL_SESSION)

        settled(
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
