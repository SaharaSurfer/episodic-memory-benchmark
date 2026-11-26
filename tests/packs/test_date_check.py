from dataclasses import replace

import pytest

from mbench.packs.checks.rules import Check
from mbench.packs.declared import (
    DROP,
    FORCE,
    EtaBounds,
    Intent,
    MutateStep,
    Pack,
    from_value,
)
from mbench.packs.loader import load
from mbench.packs.spec import Then
from tests.packs.base.behaviour import (
    DECISION_STEP,
    REPAIR_AND_RETURN,
    REPAIR_OR_RETIRE,
    REPAIR_STEP,
    RETURN_STEP,
    SCOPE,
    with_intents,
)
from tests.packs.base.errors import load_error
from tests.packs.base.pack import ASTRONOMER, REFOCUS_TELESCOPE
from tests.packs.base.samplers import (
    INSTALL_DAYS,
    INSTALLED_ON,
    drawing_the_install_day,
)

RETURN = (REPAIR_AND_RETURN.name, "step 1")


def _dated(intent: Intent) -> Pack:
    """The synthetic pack with an install day, the intent added."""

    # The install day is a `DayOffset` an ETA can read `from_value`.
    return with_intents(intent, base=drawing_the_install_day(INSTALL_DAYS))


def _returning(
    after: tuple[int, int], then: Then, eta: EtaBounds | None
) -> Intent:
    """The repair arc, its return step windowed as given."""

    returned = replace(RETURN_STEP, after=after, then=then, eta=eta)

    return replace(REPAIR_AND_RETURN, steps=(REPAIR_STEP, returned))


def _deciding(after: tuple[int, int], then: Then, eta: EtaBounds) -> Intent:
    """The repair-or-retire arc, its decision windowed as given."""

    decision = replace(DECISION_STEP, after=after, then=then, eta=eta)

    return replace(REPAIR_OR_RETIRE, steps=(REPAIR_STEP, decision))


@pytest.mark.parametrize(
    ("intent", "names"),
    [
        pytest.param(
            # Three sessions after the repair are at least three days.
            _returning(after=(3, 4), then=DROP, eta=(1, 2)),
            RETURN,
            id="a-drop-steps-hi-below-its-windows-min",
        ),
        pytest.param(
            # Reserved at the third session after the repair, which is at
            # least three days later.
            _returning(after=(1, 3), then=FORCE, eta=(1, 2)),
            RETURN,
            id="a-force-steps-hi-below-its-windows-max",
        ),
        pytest.param(
            _deciding(after=(1, 3), then=FORCE, eta=(None, 2)),
            (REPAIR_OR_RETIRE.name, "step 1"),
            id="a-one-ofs-hi-below-its-windows-max",
        ),
        pytest.param(
            # No session fits, whatever the window.
            _returning(after=(1, 3), then=DROP, eta=(5, 4)),
            RETURN,
            id="a-steps-lo-above-its-hi",
        ),
    ],
)
def test_an_eta_that_cant_be_met_fails_only_its_check(
    intent: Intent, names: tuple[str, ...]
) -> None:
    error = load_error(_dated(intent))

    (failure,) = error.failures
    assert error.checks == {Check.DATES_CAN_BE_MET}
    assert failure.names == names


@pytest.mark.parametrize(
    ("after", "then", "eta"),
    [
        pytest.param(
            (1, 3), DROP, (1, 2), id="the-refused-force-step-as-a-drop-step"
        ),
        # One session later would be four days after the repair.
        pytest.param((3, 4), DROP, (1, 3), id="a-drop-steps-hi-at-its-min"),
        pytest.param((1, 3), FORCE, (1, 3), id="a-force-steps-hi-at-its-max"),
        # The install day is unknown at load, so the bound must never reach
        # the date test.
        pytest.param(
            (1, 3),
            FORCE,
            (from_value(INSTALLED_ON), 3),
            id="an-eta-with-lo-from-value",
        ),
    ],
)
def test_an_eta_its_window_can_meet_loads(
    after: tuple[int, int], then: Then, eta: EtaBounds
) -> None:
    load(_dated(_returning(after=after, then=then, eta=eta)))


def test_an_eta_counts_from_the_step_before_it_not_the_intents_start() -> None:
    # The return is at least five days after the repair, and the refocus two
    # sessions later: two days after the return is in time, though seven
    # after the repair would not be.
    refocus = MutateStep(
        REFOCUS_TELESCOPE,
        referent=SCOPE,
        initiator=ASTRONOMER.name,
        after=(1, 2),
        then=FORCE,
        eta=(None, 2),
    )
    intent = replace(
        REPAIR_AND_RETURN,
        steps=(
            REPAIR_STEP,
            replace(RETURN_STEP, after=(1, 3), then=FORCE, eta=(5, None)),
            refocus,
        ),
    )

    load(_dated(intent))


def test_a_malformed_window_is_left_to_its_own_check() -> None:
    # A window of zero sessions would put the return in the repair's session,
    # a day short of its ETA; the window check alone reports it.
    intent = _returning(after=(0, 0), then=FORCE, eta=(1, None))

    error = load_error(_dated(intent))

    assert error.checks == {Check.WINDOW_WELL_FORMED}


def test_a_malformed_window_leaves_the_intents_other_steps_judged() -> None:
    # The first step can't have a window, as it has no step to count from.
    repair = replace(REPAIR_STEP, after=(1, 2), then=FORCE)
    returned = replace(RETURN_STEP, after=(1, 3), then=FORCE, eta=(1, 2))
    intent = replace(REPAIR_AND_RETURN, steps=(repair, returned))

    error = load_error(_dated(intent))

    assert {(failure.check, failure.names) for failure in error.failures} == {
        (Check.WINDOW_WELL_FORMED, (REPAIR_AND_RETURN.name, "step 0")),
        (Check.DATES_CAN_BE_MET, RETURN),
    }
