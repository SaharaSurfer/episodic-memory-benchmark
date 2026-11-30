from itertools import combinations, product

import pytest

from mbench.challenge.construction import Room, SlotPoint

LAST_WRITE = SlotPoint(1, 0)


def _room(live_sessions: tuple[int, ...] = (2, 3, 4), touched: int = 1) -> Room:
    """A pair last written in session 1 and last touched in the session."""

    return Room(LAST_WRITE, SlotPoint(touched, 0), live_sessions)


def test_a_lone_write_takes_every_live_session_after_the_last_write() -> None:
    assert _room().sessions(LAST_WRITE, later=0, conflict=False) == (2, 3, 4)


def test_a_write_keeps_a_live_session_back_for_each_write_after_it() -> None:
    room = _room((2, 3, 4, 5))

    assert room.sessions(LAST_WRITE, later=1, conflict=False) == (2, 3, 4)
    assert room.sessions(LAST_WRITE, later=3, conflict=False) == (2,)


def test_a_write_with_fewer_live_sessions_than_writes_has_none() -> None:
    # Three writes over two sessions, and a pair takes one a session.
    room = _room((2, 3))

    assert room.sessions(LAST_WRITE, later=2, conflict=False) == ()


def test_a_write_follows_an_injected_write_on_the_pair() -> None:
    room = _room((2, 3, 4, 5))

    assert room.sessions(SlotPoint(3, 7), later=1, conflict=False) == (4,)


def test_a_conflict_takes_only_the_live_sessions_after_the_last_touch() -> None:
    room = _room((2, 3, 4), touched=3)

    assert room.sessions(LAST_WRITE, later=0, conflict=True) == (4,)
    # A top-up alone ignores the touch, a READ say, that it may follow.
    assert room.sessions(LAST_WRITE, later=0, conflict=False) == (2, 3, 4)


def test_a_conflict_follows_the_later_of_the_last_write_and_touch() -> None:
    room = _room((2, 3, 4, 5), touched=3)

    assert room.sessions(SlotPoint(4, 2), later=0, conflict=True) == (5,)


def test_a_conflict_touched_in_the_last_live_session_has_no_room() -> None:
    room = _room((2, 3, 4), touched=4)

    assert room.sessions(LAST_WRITE, later=0, conflict=True) == ()


def test_a_top_up_before_a_conflict_with_no_untouched_session_has_none() -> (
    None
):
    # A session is left for the top-up, but none after the last touch for
    # the conflict after it.
    room = _room((2, 3, 4), touched=4)

    assert room.sessions(LAST_WRITE, later=1, conflict=True) == ()
    assert room.sessions(LAST_WRITE, later=1, conflict=False) == (2, 3)


def test_a_top_up_before_a_conflict_keeps_a_session_back_for_it() -> None:
    room = _room((2, 3, 4), touched=3)

    assert room.sessions(LAST_WRITE, later=1, conflict=True) == (2, 3)


@pytest.mark.parametrize("conflict", [False, True])
def test_room_for_the_first_of_the_writes_is_room_for_each(
    conflict: bool,
) -> None:
    # Every way to place the writes, each in a session it is offered, over
    # every room of up to four live sessions, gaps included, and every last
    # touch: what the filter, asking for the first alone, relies on.
    rooms = [
        _room(live_sessions, touched)
        for size in range(5)
        for live_sessions in combinations((2, 3, 4, 5), size)
        for touched in range(1, 6)
    ]
    checked = 0
    for room, writes in product(rooms, range(1, 5)):
        if not room.sessions(LAST_WRITE, later=writes - 1, conflict=conflict):
            continue
        _assert_each_has_room(room, LAST_WRITE, writes, conflict=conflict)
        checked += 1

    # Not vacuous: the guard leaves some rooms to check.
    assert checked


def _assert_each_has_room(
    room: Room, after: SlotPoint, writes: int, *, conflict: bool
) -> None:
    """Every write left finds a session, whichever the ones before took."""

    if writes == 0:
        return
    offered = room.sessions(after, later=writes - 1, conflict=conflict)
    assert offered, (room, after, writes)
    for session in offered:
        _assert_each_has_room(
            room, SlotPoint(session, 0), writes - 1, conflict=conflict
        )
