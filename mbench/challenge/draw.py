from collections.abc import Callable, Hashable, Iterator, Sequence
from enum import StrEnum, auto
from random import Random


class EvidencePosition(StrEnum):
    """The third of the scenario holding the session of the version asked."""

    FIRST = auto()
    MIDDLE = auto()
    LAST = auto()


_THIRDS = tuple(EvidencePosition)


def position_of(session: int, sessions: int) -> EvidencePosition:
    """The third of a scenario of sessions 1 to `sessions` holding one."""

    # A session is placed by its middle, so thirds that can't be equal are
    # symmetric: 3, 2 and 3 sessions of 8.
    return _THIRDS[3 * (2 * session - 1) // (2 * sessions)]


def stratified_order[T, R: Hashable](
    items: Sequence[T],
    relation: Callable[[T], R],
    position: Callable[[T], EvidencePosition],
    stream: Random,
) -> Iterator[T]:
    """Every item once, each drawn by relation, then position, then item."""

    left = list(items)

    # Each draw is over the items left, so a failed one never comes back and
    # a rare stratum keeps its share of the redraw.
    while left:
        # By first appearance, so the order the stream picks from is stable.
        relations = list(dict.fromkeys(relation(item) for item in left))
        drawn_relation = stream.choice(relations)
        in_relation = [
            item for item in left if relation(item) == drawn_relation
        ]

        positions = [
            third
            for third in _THIRDS
            if any(position(item) == third for item in in_relation)
        ]
        drawn_position = stream.choice(positions)
        in_stratum = [
            item for item in in_relation if position(item) == drawn_position
        ]

        drawn = stream.choice(in_stratum)
        left.remove(drawn)
        yield drawn


class DatedPosition(StrEnum):
    """Where on the pair's chain the version asked is."""

    FIRST = auto()
    # Any version between the first and the last.
    MIDDLE = auto()
    LAST = auto()


def dated_position(index: int, versions: int) -> DatedPosition:
    """The position of the version at the index on a chain of `versions`."""

    # Read last first, so the one version of a single-version chain is the
    # latest, as the latest mode asks it.
    if index == versions - 1:
        return DatedPosition.LAST
    if index == 0:
        return DatedPosition.FIRST
    return DatedPosition.MIDDLE


def version_asked(versions: int, stream: Random) -> int:
    """The index of a version drawn by position, then within its position."""

    by_position: dict[DatedPosition, list[int]] = {}
    for index in range(versions):
        by_position.setdefault(dated_position(index, versions), []).append(
            index
        )

    # Each position the chain has is equally likely, whatever its length:
    # the middle at four versions is either inner one.
    drawn = stream.choice(list(by_position))

    return stream.choice(by_position[drawn])
