import pytest
from hypothesis import given
from hypothesis import strategies as st

from mbench.core.dates import (
    DateBounds,
    DateConstraint,
    GapBounds,
    feasible,
    gap_bounds,
    next_bounds,
)
from tests.core.datings import chain, extends, meets


def test_an_unconstrained_session_has_no_latest_date() -> None:
    assert next_bounds(3, [], [10, 12]) == DateBounds(earliest=12, latest=None)


def test_a_window_gives_the_later_session_a_latest_date() -> None:
    window = DateConstraint(earlier=1, later=2, lower=0, upper=5)

    assert next_bounds(2, [*chain(2), window], [10]) == DateBounds(
        earliest=11, latest=15
    )


def test_an_eta_gives_the_later_session_an_earliest_date() -> None:
    eta = DateConstraint(earlier=1, later=2, lower=7)

    assert next_bounds(2, [*chain(2), eta], [10]) == DateBounds(
        earliest=17, latest=None
    )


def test_a_bound_counts_from_the_fixed_date_of_its_earlier_session() -> None:
    # Counted from session 2's fixed day 12; from session 1's day 10 it
    # would be days 17 to 19.
    eta = DateConstraint(earlier=2, later=3, lower=7, upper=9)

    assert next_bounds(3, [*chain(3), eta], [10, 12]) == DateBounds(
        earliest=19, latest=21
    )


def test_a_window_two_sessions_ahead_narrows_the_session_between() -> None:
    window = DateConstraint(earlier=1, later=3, lower=0, upper=5)

    assert next_bounds(3, [*chain(3), window], [10]) == DateBounds(
        earliest=11, latest=14
    )


def test_an_eta_two_sessions_ahead_pulls_the_session_between_forward() -> None:
    # Session 3 must be 10 days after session 1 and at most 2 after session
    # 2, so session 2 can't be before day 8.
    constraints = [
        *chain(3),
        DateConstraint(earlier=1, later=3, lower=10),
        DateConstraint(earlier=2, later=3, lower=0, upper=2),
    ]

    assert next_bounds(3, constraints, [0]) == DateBounds(
        earliest=8, latest=None
    )


def test_an_infeasible_constraint_set_has_no_bounds() -> None:
    squeeze = DateConstraint(earlier=1, later=4, lower=0, upper=2)

    assert not feasible(4, [*chain(4), squeeze])
    assert next_bounds(4, [*chain(4), squeeze], [0]) is None


def test_bounds_keep_the_sessions_in_order() -> None:
    # Met only by session 2 before session 1, which no session order allows.
    backwards = DateConstraint(earlier=1, later=2, lower=-5, upper=-1)

    assert next_bounds(2, [backwards], [0]) is None


def test_a_fixed_date_that_breaks_a_bound_leaves_no_bounds() -> None:
    window = DateConstraint(earlier=1, later=2, lower=0, upper=5)

    assert next_bounds(3, [*chain(3), window], [0, 9]) is None


@pytest.mark.parametrize(
    "fixed",
    [
        pytest.param([], id="no session fixed"),
        pytest.param([0, 1, 2], id="every session fixed"),
    ],
)
def test_bounds_need_a_fixed_session_and_one_left_to_date(
    fixed: list[int],
) -> None:
    with pytest.raises(ValueError, match="leave no session after them"):
        next_bounds(3, chain(3), fixed)


@st.composite
def gapped_known_assignment(
    draw: st.DrawFn,
) -> tuple[int, list[DateConstraint]]:
    """Sessions with day gaps, and constraints one drawn dating meets."""

    num_sessions = draw(st.integers(min_value=2, max_value=8))
    gaps = draw(
        st.lists(
            st.integers(min_value=1, max_value=10),
            min_size=num_sessions - 1,
            max_size=num_sessions - 1,
        )
    )
    dates = [0]
    for gap in gaps:
        dates.append(dates[-1] + gap)

    sessions = st.integers(min_value=1, max_value=num_sessions)
    pairs = draw(st.lists(st.tuples(sessions, sessions), max_size=12))

    constraints = chain(num_sessions)
    for first, second in pairs:
        earlier, later = sorted((first, second))
        gap = dates[later - 1] - dates[earlier - 1]
        slack_below = draw(st.integers(min_value=0, max_value=5))
        slack_above = draw(st.integers(min_value=0, max_value=5) | st.none())
        constraints.append(
            DateConstraint(
                earlier=earlier,
                later=later,
                lower=gap - slack_below,
                upper=None if slack_above is None else gap + slack_above,
            )
        )

    return num_sessions, constraints


@given(gapped_known_assignment(), st.data())
def test_any_date_within_each_sessions_bounds_meets_every_constraint(
    drawn: tuple[int, list[DateConstraint]], data: st.DataObject
) -> None:
    num_sessions, constraints = drawn

    dates = [data.draw(st.integers(min_value=-100, max_value=100))]
    while len(dates) < num_sessions:
        bounds = next_bounds(num_sessions, constraints, dates)
        assert bounds is not None
        earliest = bounds.earliest
        latest = earliest + 20 if bounds.latest is None else bounds.latest
        dates.append(
            data.draw(st.integers(min_value=earliest, max_value=latest))
        )

    assert all(meets(dates, constraint) for constraint in constraints)


SMALL_BOUND = 3


@st.composite
def small_gapped_constraints(
    draw: st.DrawFn,
) -> tuple[int, list[DateConstraint], list[int]]:
    """Gapped sessions, small bounds, and the first few sessions' dates."""

    num_sessions = draw(st.integers(min_value=2, max_value=5))
    sessions = st.integers(min_value=1, max_value=num_sessions)
    bounds = st.integers(min_value=-SMALL_BOUND, max_value=SMALL_BOUND)
    drawn = draw(
        st.lists(
            st.tuples(sessions, sessions, bounds, bounds | st.none()),
            max_size=8,
        )
    )

    constraints = chain(num_sessions)
    for first, second, lower, upper in drawn:
        earlier, later = sorted((first, second))
        constraints.append(DateConstraint(earlier, later, lower, upper))

    num_fixed = draw(st.integers(min_value=1, max_value=num_sessions - 1))
    fixed = [draw(st.integers(min_value=-10, max_value=10))]
    for _ in range(num_fixed - 1):
        fixed.append(fixed[-1] + draw(st.integers(min_value=1, max_value=4)))

    return num_sessions, constraints, fixed


# Past any finite latest date these small bounds and fixed dates allow, so
# a session given no latest date where it has one is caught.
FAR = 100


@given(small_gapped_constraints())
def test_the_bounds_are_the_furthest_dates_that_still_extend(
    drawn: tuple[int, list[DateConstraint], list[int]],
) -> None:
    num_sessions, constraints, fixed = drawn

    bounds = next_bounds(num_sessions, constraints, fixed)

    if bounds is None:
        assert not extends(num_sessions, constraints, fixed)
        return

    def extends_to(date: int) -> bool:
        """Whether the next session at date extends to a full dating."""

        return extends(num_sessions, constraints, [*fixed, date])

    assert extends_to(bounds.earliest)
    assert not extends_to(bounds.earliest - 1)
    if bounds.latest is None:
        assert extends_to(bounds.earliest + FAR)
    else:
        assert extends_to(bounds.latest)
        assert not extends_to(bounds.latest + 1)


def test_an_unconstrained_gap_has_no_longest() -> None:
    assert gap_bounds(3, chain(3), 1, 3) == GapBounds(shortest=2, longest=None)


def test_a_window_gives_a_gap_across_it_a_longest() -> None:
    window = DateConstraint(earlier=1, later=3, lower=0, upper=5)

    assert gap_bounds(3, [*chain(3), window], 2, 3) == GapBounds(
        shortest=1, longest=4
    )


@given(small_gapped_constraints(), st.data())
def test_a_gaps_bounds_are_the_furthest_gaps_a_dating_has(
    drawn: tuple[int, list[DateConstraint], list[int]], data: st.DataObject
) -> None:
    num_sessions, constraints, _ = drawn
    sessions = st.integers(min_value=1, max_value=num_sessions)
    earlier, later = sorted((data.draw(sessions), data.draw(sessions)))

    bounds = gap_bounds(num_sessions, constraints, earlier, later)

    if bounds is None:
        assert not feasible(num_sessions, constraints)
        return

    def dated_with(gap: int) -> bool:
        """Whether some dating has the later session the gap after."""

        pin = DateConstraint(earlier, later, lower=gap, upper=gap)
        return feasible(num_sessions, [*constraints, pin])

    assert dated_with(bounds.shortest)
    assert not dated_with(bounds.shortest - 1)
    if bounds.longest is None:
        assert dated_with(bounds.shortest + FAR)
    else:
        assert dated_with(bounds.longest)
        assert not dated_with(bounds.longest + 1)
