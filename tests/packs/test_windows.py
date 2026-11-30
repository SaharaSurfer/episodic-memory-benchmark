import pytest

from mbench.packs.spec import Then, Window, counts_from


@pytest.mark.parametrize(
    ("then", "placed"), [(Then.FORCE, 8), (Then.DROP, 5)], ids=["force", "drop"]
)
def test_a_step_is_placed_where_generation_may_have_to_run_it(
    then: Then, placed: int
) -> None:
    # An obligation is run at its window's last session at the latest; an
    # option is taken, if at all, from the first.
    assert Window(2, 5, then).placed(3) == placed


def test_a_step_counts_from_the_latest_session_it_follows() -> None:
    assert counts_from((1, 4, 2)) == 4


def test_given_its_session_a_step_counts_only_from_an_earlier_one() -> None:
    # A write in the step's own session may come after it.
    assert counts_from((1, 3, 5), session=5) == 3


def test_a_step_following_nothing_earlier_has_nothing_to_count_from() -> None:
    with pytest.raises(ValueError, match="nothing before session 2"):
        counts_from((2, 3), session=2)
