import pytest

from mbench.packs.spec import (
    LoadedDisclosureStep,
    LoadedIntent,
    Then,
    Window,
    step_groups,
)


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


def test_a_groups_first_step_is_the_one_that_starts_it() -> None:
    window = Window(1, 1, Then.FORCE)
    intent = LoadedIntent(
        "errand",
        roles={},
        steps=tuple(
            LoadedDisclosureStep(
                "scope", "astronomer", "logbook", window if waits else None
            )
            for waits in [False, False, True, False, True, True]
        ),
    )

    # Numbered by step, not by group: only the first group starts at its own.
    assert [intent.first_step(group) for group in range(4)] == [0, 2, 4, 5]
