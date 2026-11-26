import pytest

from mbench.packs.spec import step_groups


@pytest.mark.parametrize(
    ("starts", "expected"),
    [
        pytest.param([], (), id="no-steps"),
        # A malformed window on the first step still opens the first group.
        pytest.param([True], ((0,),), id="first-step-starting-a-group"),
        pytest.param(
            [False, False, True, False, True, True],
            ((0, 1), (2, 3), (4,), (5,)),
            id="others-join-the-group-before",
        ),
    ],
)
def test_a_step_that_waits_starts_a_group_and_the_others_join_it(
    starts: list[bool], expected: tuple[tuple[int, ...], ...]
) -> None:
    assert step_groups(starts) == expected
