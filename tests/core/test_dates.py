import itertools

import pytest
from hypothesis import given
from hypothesis import strategies as st

from mbench.core.dates import DateConstraint, dating, feasible


def chain(num_sessions: int) -> list[DateConstraint]:
    """A gap of at least one day between each pair of consecutive sessions."""

    return [
        DateConstraint(earlier=session, later=session + 1, lower=1)
        for session in range(1, num_sessions)
    ]


def test_no_constraints_are_feasible() -> None:
    assert feasible(4, [])


@pytest.mark.parametrize(("upper", "expected"), [(3, True), (2, False)])
def test_an_upper_bound_across_four_sessions_needs_three_days(
    upper: int, expected: bool
) -> None:
    squeeze = DateConstraint(earlier=1, later=4, lower=0, upper=upper)

    assert feasible(4, [*chain(4), squeeze]) is expected


@pytest.mark.parametrize(("lower", "expected"), [(5, False), (4, True)])
def test_a_lower_bound_meets_an_upper_bound_on_the_same_pair(
    lower: int, expected: bool
) -> None:
    constraints = [
        DateConstraint(earlier=1, later=2, lower=lower),
        DateConstraint(earlier=1, later=2, lower=0, upper=4),
    ]

    assert feasible(2, constraints) is expected


def test_a_lower_bound_inside_a_shorter_upper_bound_is_infeasible() -> None:
    # The outer span holds the inner 10 days plus the two one-day gaps
    # around it, so it needs 12 days and has at most 11.
    constraints = [
        *chain(5),
        DateConstraint(earlier=2, later=4, lower=10),
        DateConstraint(earlier=1, later=5, lower=0, upper=11),
    ]

    assert not feasible(5, constraints)


@pytest.mark.parametrize("lower", [-100, 1, 100])
def test_a_constraint_with_no_upper_bound_is_never_infeasible_alone(
    lower: int,
) -> None:
    assert feasible(3, [DateConstraint(earlier=1, later=3, lower=lower)])


def test_a_session_is_zero_days_from_itself() -> None:
    assert feasible(1, [DateConstraint(earlier=1, later=1, lower=0, upper=0)])
    assert not feasible(1, [DateConstraint(earlier=1, later=1, lower=1)])


@st.composite
def constraints_of_a_known_assignment(
    draw: st.DrawFn,
) -> tuple[int, list[DateConstraint]]:
    """A session count and constraints that one drawn date assignment meets."""

    num_sessions = draw(st.integers(min_value=1, max_value=8))
    dates = draw(
        st.lists(
            st.integers(min_value=-50, max_value=50),
            min_size=num_sessions,
            max_size=num_sessions,
        )
    )
    pairs = draw(
        st.lists(
            st.tuples(
                st.integers(min_value=1, max_value=num_sessions),
                st.integers(min_value=1, max_value=num_sessions),
            ),
            max_size=20,
        )
    )

    constraints = []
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


@given(constraints_of_a_known_assignment())
def test_constraints_a_date_assignment_meets_are_feasible(
    drawn: tuple[int, list[DateConstraint]],
) -> None:
    num_sessions, constraints = drawn

    assert feasible(num_sessions, constraints)


SMALL_BOUND = 3


@st.composite
def small_constraints(draw: st.DrawFn) -> tuple[int, list[DateConstraint]]:
    """A few sessions and constraints with bounds of at most SMALL_BOUND."""

    num_sessions = draw(st.integers(min_value=1, max_value=4))
    sessions = st.integers(min_value=1, max_value=num_sessions)
    bounds = st.integers(min_value=-SMALL_BOUND, max_value=SMALL_BOUND)
    drawn = draw(
        st.lists(
            st.tuples(sessions, sessions, bounds, bounds | st.none()),
            max_size=8,
        )
    )

    constraints = []
    for first, second, lower, upper in drawn:
        earlier, later = sorted((first, second))
        constraints.append(
            DateConstraint(
                earlier=earlier, later=later, lower=lower, upper=upper
            )
        )

    return num_sessions, constraints


def meets(dates: tuple[int, ...], constraint: DateConstraint) -> bool:
    """Whether dates, session 1's first, meet the constraint's bounds."""

    gap = dates[constraint.later - 1] - dates[constraint.earlier - 1]

    return constraint.lower <= gap and (
        constraint.upper is None or gap <= constraint.upper
    )


@given(small_constraints())
def test_feasible_agrees_with_a_search_over_every_small_dating(
    drawn: tuple[int, list[DateConstraint]],
) -> None:
    num_sessions, constraints = drawn

    # If any dating works, so do the shortest distances from a start one
    # zero-day step before every session. A shortest path crosses at most
    # num_sessions - 1 constraints, so each distance lies in this range.
    days = range(-SMALL_BOUND * (num_sessions - 1), 1)
    found = any(
        all(meets(dates, constraint) for constraint in constraints)
        for dates in itertools.product(days, repeat=num_sessions)
    )

    assert feasible(num_sessions, constraints) is found


@given(small_constraints())
def test_a_dating_meets_every_bound_it_was_found_for(
    drawn: tuple[int, list[DateConstraint]],
) -> None:
    num_sessions, constraints = drawn

    days = dating(num_sessions, constraints)

    if days is not None:
        assert all(meets(tuple(days[1:]), bound) for bound in constraints)


@given(small_constraints(), st.data())
def test_a_dating_is_found_from_any_start_iff_from_none(
    drawn: tuple[int, list[DateConstraint]], data: st.DataObject
) -> None:
    num_sessions, constraints = drawn
    near = data.draw(
        st.lists(
            st.integers(min_value=-20, max_value=20),
            min_size=num_sessions + 1,
            max_size=num_sessions + 1,
        )
    )

    days = dating(num_sessions, constraints, near=near)

    assert (days is not None) is feasible(num_sessions, constraints)
    if days is not None:
        assert all(meets(tuple(days[1:]), bound) for bound in constraints)


def test_a_dating_cannot_start_from_one_of_other_sessions() -> None:
    with pytest.raises(ValueError, match="2 sessions cannot start one of 3"):
        dating(3, [], near=[0, 0, 0])


@pytest.mark.parametrize(
    ("earlier", "later"),
    [
        pytest.param(0, 2, id="before session 1"),
        pytest.param(1, 4, id="past the last session"),
        pytest.param(2, 1, id="reversed"),
    ],
)
def test_a_constraint_outside_the_sessions_is_a_caller_bug(
    earlier: int, later: int
) -> None:
    with pytest.raises(ValueError):
        feasible(3, [DateConstraint(earlier=earlier, later=later, lower=1)])
