from dataclasses import replace
from typing import Any

import pytest

from mbench.packs.checks.rules import Check
from mbench.packs.declared import (
    ANY,
    Alt,
    Each,
    Existing,
    InitStep,
    Intent,
    MutateStep,
    live,
    value,
)
from mbench.packs.loader import load
from tests.packs.base.behaviour import (
    ATTACH,
    CAMERA_ROLE,
    DECISION_STEP,
    INSTALL,
    INSTALL_AND_ATTACH,
    INSTALL_AND_REFOCUS,
    REPAIR_OR_RETIRE,
    REPAIR_STEP,
    RETIRE,
    RETURN_AND_ATTACH,
    SCOPE,
    SEND_FOR_REPAIR,
    with_intents,
)
from tests.packs.base.errors import load_error
from tests.packs.base.pack import (
    ASTRONOMER,
    ATTACH_CAMERA,
    CAMERA,
    CONDITION,
    INSTALL_TELESCOPE,
    MOUNTED_ON,
    OPTICS,
    REFOCUS_TELESCOPE,
    REPAIR_TELESCOPE,
    TELESCOPE,
)
from tests.packs.base.values import OBSERVING, REFRACTOR

OTHER_SCOPE = "other_scope"
MOUNTED_CAMERA = "mounted_camera"


def _install(**fields: Any) -> Intent:
    """The INIT on its own, its step with these fields, beside a telescope."""

    (step,) = INSTALL.steps
    assert isinstance(step, InitStep)

    return replace(
        INSTALL,
        roles={OTHER_SCOPE: Existing(TELESCOPE)},
        steps=(replace(step, **fields),),
    )


def _repair(role: Existing | Each, **fields: Any) -> Intent:
    """The repair on its own, its step with these fields, on this role."""

    (step,) = SEND_FOR_REPAIR.steps
    assert isinstance(step, MutateStep)

    return replace(
        SEND_FOR_REPAIR,
        roles={SCOPE: role},
        steps=(replace(step, **fields),),
    )


def _attach_to(role: Existing) -> Intent:
    """The camera attach, its scope role this one."""

    return replace(ATTACH, roles={SCOPE: role})


# A camera created, then refocused as if it were a telescope.
REFOCUS_A_CAMERA = replace(
    INSTALL_AND_ATTACH,
    steps=(
        *INSTALL_AND_ATTACH.steps,
        MutateStep(
            REFOCUS_TELESCOPE, referent=CAMERA_ROLE, initiator=ASTRONOMER.name
        ),
    ),
)

# A camera created, then a second one mounted on the first.
MOUNT_ON_A_CAMERA = replace(
    INSTALL_AND_ATTACH,
    steps=(
        *INSTALL_AND_ATTACH.steps,
        InitStep(
            ATTACH_CAMERA,
            creates=MOUNTED_CAMERA,
            links={MOUNTED_ON: CAMERA_ROLE},
            initiator=ASTRONOMER.name,
        ),
    ),
)


def _made_by_a_mutate(intent: Intent) -> Intent:
    """The arc, its telescope made by a repair in place of the install."""

    _, *rest = intent.steps
    made = InitStep(REPAIR_TELESCOPE, creates=SCOPE, initiator=ASTRONOMER.name)

    return replace(intent, steps=(made, *rest))


def _alternative_naming_an_init() -> Intent:
    """The decision arc, its retire alternative's second step naming an INIT."""

    (retire,) = RETIRE.steps
    assert isinstance(retire, MutateStep)
    misnamed = Alt((retire, replace(retire, action_type=INSTALL_TELESCOPE)))
    decision = replace(
        DECISION_STEP, alternatives=(RETURN_AND_ATTACH, misnamed)
    )

    return replace(REPAIR_OR_RETIRE, steps=(REPAIR_STEP, decision))


def _at(intent: Intent, step: int, *names: str) -> tuple[str, ...]:
    """The names of a failure at the intent's step."""

    return (intent.name, f"step {step}", *names)


@pytest.mark.parametrize(
    ("intent", "names"),
    [
        pytest.param(
            _install(action_type=REPAIR_TELESCOPE),
            _at(INSTALL, 0, REPAIR_TELESCOPE),
            id="init-step-naming-a-mutate",
        ),
        pytest.param(
            _repair(Existing(TELESCOPE), action_type=INSTALL_TELESCOPE),
            _at(SEND_FOR_REPAIR, 0, INSTALL_TELESCOPE),
            id="mutate-step-naming-an-init",
        ),
        pytest.param(
            _repair(Existing(CAMERA)),
            _at(SEND_FOR_REPAIR, 0, SCOPE),
            id="referent-of-another-type",
        ),
        pytest.param(
            REFOCUS_A_CAMERA,
            _at(REFOCUS_A_CAMERA, 2, CAMERA_ROLE),
            id="created-referent-of-another-type",
        ),
        pytest.param(
            _attach_to(Existing(CAMERA)),
            _at(ATTACH, 0, MOUNTED_ON),
            id="link-to-a-role-of-a-type-it-does-not-target",
        ),
        pytest.param(
            MOUNT_ON_A_CAMERA,
            _at(MOUNT_ON_A_CAMERA, 2, MOUNTED_ON),
            id="link-to-a-created-role-of-a-type-it-does-not-target",
        ),
        pytest.param(
            _install(links={MOUNTED_ON: OTHER_SCOPE}),
            _at(INSTALL, 0, MOUNTED_ON),
            id="link-the-init-type-does-not-declare",
        ),
        pytest.param(
            _repair(Existing(ANY)),
            _at(SEND_FOR_REPAIR, 0, SCOPE),
            id="open-referent-with-no-filter",
        ),
        pytest.param(
            _repair(Existing(ANY, where=live)),
            _at(SEND_FOR_REPAIR, 0, SCOPE),
            id="open-referent-whose-filter-fixes-no-type",
        ),
        pytest.param(
            # Only a camera has optics.
            _repair(Existing(ANY, where=value(OPTICS, REFRACTOR))),
            _at(SEND_FOR_REPAIR, 0, SCOPE),
            id="open-referent-whose-filter-fixes-another-type",
        ),
        pytest.param(
            _attach_to(Existing(ANY)),
            _at(ATTACH, 0, MOUNTED_ON),
            id="link-to-an-open-role-with-no-filter",
        ),
        pytest.param(
            _made_by_a_mutate(INSTALL_AND_REFOCUS),
            _at(INSTALL_AND_REFOCUS, 0, REPAIR_TELESCOPE),
            id="referent-made-by-a-mutate-is-reported-where-made",
        ),
        pytest.param(
            _made_by_a_mutate(INSTALL_AND_ATTACH),
            _at(INSTALL_AND_ATTACH, 0, REPAIR_TELESCOPE),
            id="link-to-a-role-made-by-a-mutate-is-reported-where-made",
        ),
        pytest.param(
            _alternative_naming_an_init(),
            _at(
                REPAIR_OR_RETIRE,
                1,
                "alternative 1",
                "step 1",
                INSTALL_TELESCOPE,
            ),
            id="step-inside-an-alternative",
        ),
    ],
)
def test_a_step_that_does_not_fit_its_action_type_is_refused(
    intent: Intent, names: tuple[str, ...]
) -> None:
    error = load_error(with_intents(intent))

    (failure,) = error.failures
    assert error.checks == {Check.STEP_FITS_ACTION_TYPE}
    assert failure.names == names


# Only a telescope has a condition.
FIXED_TO_A_TELESCOPE = Existing(ANY, where=live & value(CONDITION, OBSERVING))


@pytest.mark.parametrize(
    "intent",
    [
        pytest.param(INSTALL_AND_ATTACH, id="link-to-a-created-role"),
        pytest.param(
            INSTALL_AND_REFOCUS, id="referent-an-earlier-step-created"
        ),
        pytest.param(_repair(FIXED_TO_A_TELESCOPE), id="open-referent"),
        pytest.param(
            _attach_to(FIXED_TO_A_TELESCOPE), id="link-to-an-open-role"
        ),
    ],
)
def test_a_step_that_fits_its_action_type_loads(intent: Intent) -> None:
    load(with_intents(intent))


def test_an_unknown_action_type_is_refused_by_the_declared_check_only() -> None:
    intent = _install(action_type="INSTAL_TELESCOPE")

    error = load_error(with_intents(intent))

    assert error.checks == {Check.STEP_ACTION_TYPE_DECLARED}


def test_an_each_role_left_open_is_refused_by_the_each_type_check_only() -> (
    None
):
    error = load_error(with_intents(_repair(Each(ANY))))

    assert error.checks == {Check.EACH_ROLE_HAS_A_TYPE}
