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


WINDOW = Window(1, 1, Then.FORCE)

# Groups (0, 1), (2, 3), (4,) and (5,).
ERRAND = LoadedIntent(
    "errand",
    roles={},
    steps=tuple(
        LoadedDisclosureStep(
            "scope", "astronomer", "logbook", WINDOW if waits else None
        )
        for waits in [False, False, True, False, True, True]
    ),
)


def test_a_groups_first_step_is_the_one_that_starts_it() -> None:
    # Numbered by step, not by group: only the first group starts at its own.
    assert [ERRAND.first_step(group) for group in range(4)] == [0, 2, 4, 5]


def test_a_step_belongs_to_the_group_that_holds_it() -> None:
    assert [ERRAND.group_of(step) for step in range(6)] == [0, 0, 1, 1, 2, 3]


def test_a_step_the_intent_lacks_has_no_group() -> None:
    with pytest.raises(ValueError, match="no step 6"):
        ERRAND.group_of(6)
