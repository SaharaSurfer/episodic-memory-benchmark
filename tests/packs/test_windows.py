import pytest

from mbench.packs.spec import Then, Window


@pytest.mark.parametrize(
    ("then", "placed"), [(Then.FORCE, 8), (Then.DROP, 5)], ids=["force", "drop"]
)
def test_a_step_is_placed_where_generation_may_have_to_run_it(
    then: Then, placed: int
) -> None:
    # An obligation is run at its window's last session at the latest; an
    # option is taken, if at all, from the first.
    assert Window(2, 5, then).placed(3) == placed
