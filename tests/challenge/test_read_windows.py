import pytest

from mbench.challenge.construction import (
    PlacementRefusal,
    ReadWindows,
    SlotPoint,
    construct_challenge,
)
from mbench.core.records.log import Log
from mbench.core.step_groups import boundaries, record_seqs
from tests.challenge.building import (
    CONFIG,
    FOUR_VERSIONS,
    NO_RESTARTS,
    SEEDS,
    TWO_VERSIONS,
    top_up_points,
    two_versions_over_seeds,
)
from tests.challenge.writer import CONDITION_UNASKED, PACK, Writer
from tests.packs.base.pack import MAGNIFICATION
from tests.packs.base.values import EXTREME, HIGH, LOW, REFLEX, SOUTH


def _after_each(base: Log) -> list[SlotPoint]:
    """The point just after each of the base's commands, in log order."""

    return [
        SlotPoint(seqs.session, seqs.last)
        for seqs in record_seqs(base)
        if seqs is not None
    ]


def test_no_top_up_goes_between_the_pairs_write_and_a_later_read() -> None:
    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    writer.attach(scope, 2)
    # Says the magnification is low: between the install's write of it and
    # the top-up's.
    writer.read(scope, 3)
    *_, read = _after_each(writer.log)

    challenges = two_versions_over_seeds(writer.log)

    assert top_up_points(challenges) == {read}
    for challenge in challenges:
        assert set(challenge.report.placement_refusals) <= {
            PlacementRefusal.READ_WINDOW
        }
    assert any(challenge.report.placement_refusals for challenge in challenges)


def test_a_top_up_after_a_same_session_read_is_built_and_its_gap_logged() -> (
    None
):
    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    # The window of the refocus a top-up mirrors closes with session 2, the
    # base's last, so every top-up follows this READ in its session.
    writer.read(scope, 2)
    writer.attach(scope, 2)
    _, read, attached = _after_each(writer.log)
    # Right after the READ, or after the camera's attach that follows it.
    gap_at = {read: 0, attached: 1}

    gaps = set()
    for challenge in two_versions_over_seeds(writer.log):
        (injection,) = challenge.injection_log
        assert injection.point in gap_at
        assert challenge.report.read_gaps == (gap_at[injection.point],)
        gaps.add(gap_at[injection.point])

    assert gaps == {0, 1}


def test_a_top_up_in_a_session_with_no_read_of_its_pair_logs_no_gap() -> None:
    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    # Before every session a top-up may take.
    writer.read(scope, 1)
    writer.attach(scope, 2)
    writer.repair(scope, 3)

    for challenge in two_versions_over_seeds(writer.log):
        assert challenge.report.read_gaps == ()


def test_a_top_up_after_a_read_of_another_pair_logs_no_gap() -> None:
    writer = Writer()
    writer.install(1, magnification=LOW)
    other = writer.install(1, SOUTH, magnification=LOW)
    # The other telescope's magnification already holds two versions, so
    # only this one's is topped up, in the session the other's READ is in.
    writer.refocus(other, 2, HIGH)
    writer.read(other, 2)
    *_, read = _after_each(writer.log)

    challenges = two_versions_over_seeds(writer.log)

    for challenge in challenges:
        assert challenge.report.read_gaps == ()
    assert read in top_up_points(challenges)


def test_the_report_holds_every_tried_candidates_reads_in_draw_order() -> None:
    writer = Writer()
    read_late = writer.install(1, magnification=LOW)
    unread = writer.install(1, SOUTH, magnification=LOW)
    # Neither writes on it, so the window counts from its install.
    writer.attach(read_late, 2)
    writer.attach(read_late, 3, model=REFLEX)
    # Both after the window's last session, so a top-up of this telescope
    # finds no point and the draw goes on.
    writer.read(read_late, 4)
    writer.read(read_late, 4)
    failed = ReadWindows((read_late, MAGNIFICATION), reads=2, windows=1)
    built = ReadWindows((unread, MAGNIFICATION), reads=0, windows=0)

    orders = set()
    for seed in range(SEEDS):
        outcome = construct_challenge(
            writer.log, CONDITION_UNASKED, CONFIG, TWO_VERSIONS, seed
        )
        orders.add(outcome.report.read_windows)

    # Drawn first, the late-read telescope is tried and fails before the
    # other builds; drawn second, it is never tried. The pairs the filter
    # refuses, every other relation, are never tried at all.
    assert orders == {(failed, built), (built,)}


def _no_value_left(*, read: bool) -> Log:
    """A telescope holding every magnification, its window maybe read after."""

    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    writer.refocus(scope, 2, HIGH)
    # Every magnification is on the pair, so no top-up has a value left.
    writer.refocus(scope, 3, EXTREME)
    # Neither writes on it, so the window counts from the last refocus.
    writer.attach(scope, 4)
    writer.attach(scope, 5, model=REFLEX)
    # After the window's last session, so it holds every point of it.
    if read:
        writer.read(scope, 6)

    return writer.log


@pytest.mark.parametrize(
    ("read", "reason"),
    [
        (False, PlacementRefusal.EXCLUSION_LIST_EMPTY),
        (True, PlacementRefusal.READ_WINDOW),
    ],
    ids=["fill-alone", "read-first"],
)
def test_a_point_in_a_read_window_is_refused_there_before_any_fill(
    read: bool, reason: PlacementRefusal
) -> None:
    # With no READ the fill refuses each point, so with one the READ
    # refuses it first.
    base = _no_value_left(read=read)
    groups = boundaries(base, PACK)
    points = len(groups[4]) + len(groups[5])

    for seed in range(SEEDS):
        outcome = construct_challenge(
            base, CONDITION_UNASKED, NO_RESTARTS, FOUR_VERSIONS, seed
        )

        assert outcome.report.placement_refusals == {reason: points}, seed
