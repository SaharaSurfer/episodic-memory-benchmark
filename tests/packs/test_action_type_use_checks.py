from dataclasses import replace

import pytest

from mbench.packs.checks.rules import Check
from mbench.packs.declared import (
    Alt,
    EventStep,
    InitStep,
    Intent,
    IntentStep,
    MutateStep,
)
from mbench.packs.loader import load
from tests.packs.base.behaviour import (
    DECISION_STEP,
    INSTALL_AND_ATTACH,
    INSTALL_AND_REFOCUS,
    REPAIR_OR_RETIRE,
    REPAIR_STEP,
    RETIRE,
    RETURN_AND_ATTACH,
    SYNTHETIC_PACK,
    with_intents,
    without_intent,
)
from tests.packs.base.errors import load_error
from tests.packs.base.pack import (
    BASE_PACK,
    REFOCUS_TELESCOPE,
    RETIRE_TELESCOPE,
)

REFOCUS_TYPO = "REFOCUS_TELESCOP"
RETIRE_TYPO = "RETIRE_TELESCOP"
INSTALL_TYPO = "INSTAL_TELESCOPE"


@pytest.mark.parametrize(
    ("intent", "action_type"),
    [
        pytest.param(INSTALL_AND_REFOCUS, REFOCUS_TELESCOPE, id="top-level"),
        pytest.param(
            REPAIR_OR_RETIRE, RETIRE_TELESCOPE, id="only-in-an-alternative"
        ),
    ],
)
def test_an_action_type_no_intent_uses_is_refused_by_name(
    intent: Intent, action_type: str
) -> None:
    # The intent left out is the only one using the ActionType.
    error = load_error(without_intent(intent.name))

    (failure,) = error.failures
    assert error.checks == {Check.EVERY_ACTION_TYPE_USED}
    assert failure.names == (action_type,)


def test_an_action_type_used_only_in_an_alternative_counts_as_used() -> None:
    top_level = {
        step.action_type
        for intent in SYNTHETIC_PACK.intents
        for step in intent.steps
        if isinstance(step, InitStep | MutateStep)
    }
    assert RETIRE_TELESCOPE not in top_level

    load(SYNTHETIC_PACK)


def test_a_pack_with_no_behaviour_block_is_not_judged_on_use() -> None:
    assert BASE_PACK.behaviour is None

    load(BASE_PACK)


def _misspelt(step: IntentStep, action_type: str) -> EventStep:
    """The event step naming this ActionType instead of its own."""

    assert isinstance(step, InitStep | MutateStep)

    return replace(step, action_type=action_type)


def _refocus_misspelt() -> Intent:
    """The refocus arc with its only refocus step misspelt."""

    install, refocus = INSTALL_AND_REFOCUS.steps

    return replace(
        INSTALL_AND_REFOCUS,
        steps=(install, _misspelt(refocus, REFOCUS_TYPO)),
    )


def _retire_misspelt() -> Intent:
    """The decision arc with its only retire step misspelt in its `one_of`."""

    (retire,) = RETIRE.steps
    misspelt = Alt((_misspelt(retire, RETIRE_TYPO),))
    decision = replace(
        DECISION_STEP, alternatives=(RETURN_AND_ATTACH, misspelt)
    )

    return replace(REPAIR_OR_RETIRE, steps=(REPAIR_STEP, decision))


def _install_misspelt() -> Intent:
    """The install arc with the INIT making its created role misspelt."""

    install, attach = INSTALL_AND_ATTACH.steps

    return replace(
        INSTALL_AND_ATTACH,
        steps=(_misspelt(install, INSTALL_TYPO), attach),
    )


# Each case is one another check would also report, were this check not to
# stop the load first.
@pytest.mark.parametrize(
    ("intent", "names"),
    [
        pytest.param(
            _refocus_misspelt(),
            (INSTALL_AND_REFOCUS.name, "step 1", REFOCUS_TYPO),
            id="check-10-would-echo-the-unused-refocus",
        ),
        pytest.param(
            _retire_misspelt(),
            (
                REPAIR_OR_RETIRE.name,
                "step 1",
                "alternative 1",
                "step 0",
                RETIRE_TYPO,
            ),
            id="check-10-would-echo-the-unused-retire-from-an-alternative",
        ),
        pytest.param(
            _install_misspelt(),
            (INSTALL_AND_ATTACH.name, "step 0", INSTALL_TYPO),
            id="role-checks-would-echo-the-role-the-later-step-links-to",
        ),
    ],
)
def test_a_step_naming_an_undeclared_action_type_is_refused_alone(
    intent: Intent, names: tuple[str, ...]
) -> None:
    error = load_error(with_intents(intent))

    (failure,) = error.failures
    assert error.checks == {Check.STEP_ACTION_TYPE_DECLARED}
    assert failure.names == names
