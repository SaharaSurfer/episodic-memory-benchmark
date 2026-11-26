from dataclasses import replace
from typing import Any

import pytest

from mbench.packs.checks.rules import Check
from mbench.packs.declared import (
    FORCE,
    Alt,
    Each,
    Existing,
    InitStep,
    Intent,
    IntentStep,
    MutateStep,
    one_of,
)
from mbench.packs.loader import load
from tests.packs.base.behaviour import (
    CAMERA_ROLE,
    DECISION_STEP,
    REPAIR_OR_RETIRE,
    REPAIR_STEP,
    RETIRE,
    SCOPE,
    with_intents,
)
from tests.packs.base.errors import load_error
from tests.packs.base.pack import (
    ASTRONOMER,
    ATTACH_CAMERA,
    CONDITION,
    INSTALL_TELESCOPE,
    MAGNIFICATION,
    MOUNTED_ON,
    OBSERVATORY,
    REFOCUS_TELESCOPE,
    REPAIR_TELESCOPE,
    RETIRE_TELESCOPE,
    RETURN_TELESCOPE,
    TELESCOPE,
)

OTHER_SCOPE = "other_scope"
SPARE = "spare"
A_TELESCOPE = Existing(TELESCOPE)


def _mutate(
    action_type: str, role: str = SCOPE, *, windowed: bool = False
) -> MutateStep:
    """A MUTATE step of the ActionType on the role, windowed if asked."""

    step = MutateStep(action_type, referent=role, initiator=ASTRONOMER.name)

    return replace(step, after=(1, 3), then=FORCE) if windowed else step


INSTALL_STEP = InitStep(
    INSTALL_TELESCOPE, creates=SCOPE, initiator=ASTRONOMER.name
)
ATTACH_STEP = InitStep(
    ATTACH_CAMERA,
    creates=CAMERA_ROLE,
    links={MOUNTED_ON: SCOPE},
    initiator=OBSERVATORY.name,
)


def _on_a_telescope(
    *steps: IntentStep, role: Existing | Each = A_TELESCOPE
) -> Intent:
    """An intent of these steps on the telescope or telescopes."""

    return Intent("double_write", roles={SCOPE: role}, steps=steps)


def _installing(*steps: IntentStep) -> Intent:
    """An intent installing a telescope, then these steps."""

    return Intent("double_write", roles={}, steps=(INSTALL_STEP, *steps))


# A camera attached to the telescope, or the telescope refocused.
ATTACH_OR_REFOCUS = one_of(
    (Alt((ATTACH_STEP,)), Alt((_mutate(REFOCUS_TELESCOPE),)))
)

# The repair then the decision, with a retire after it in the same session:
# it clashes in both alternatives, and is reported once.
RETIRE_AFTER_THE_DECISION = replace(
    REPAIR_OR_RETIRE,
    steps=(REPAIR_STEP, DECISION_STEP, _mutate(RETIRE_TELESCOPE)),
)


@pytest.mark.parametrize(
    ("intent", "names"),
    [
        pytest.param(
            _on_a_telescope(
                _mutate(REPAIR_TELESCOPE), _mutate(RETURN_TELESCOPE)
            ),
            ("double_write", "step group 0", SCOPE, CONDITION),
            id="two-mutates-of-one-relation",
        ),
        pytest.param(
            _on_a_telescope(
                _mutate(REPAIR_TELESCOPE),
                _mutate(REFOCUS_TELESCOPE, windowed=True),
                _mutate(REFOCUS_TELESCOPE),
            ),
            ("double_write", "step group 1", SCOPE, MAGNIFICATION),
            id="two-mutates-in-a-later-step-group",
        ),
        pytest.param(
            _installing(_mutate(REFOCUS_TELESCOPE)),
            ("double_write", "step group 0", SCOPE, MAGNIFICATION),
            id="init-then-mutate-of-the-created-role",
        ),
        pytest.param(
            # The entry status sets it, not the INIT's provenance.
            _installing(_mutate(REPAIR_TELESCOPE)),
            ("double_write", "step group 0", SCOPE, CONDITION),
            id="init-then-status-move-of-the-created-role",
        ),
        pytest.param(
            _installing(ATTACH_OR_REFOCUS),
            ("double_write", "step group 0", SCOPE, MAGNIFICATION),
            id="second-write-in-one-alternative-only",
        ),
        pytest.param(
            RETIRE_AFTER_THE_DECISION,
            (REPAIR_OR_RETIRE.name, "step group 1", SCOPE, CONDITION),
            id="a-step-after-the-one-of-in-its-group",
        ),
        pytest.param(
            _on_a_telescope(
                one_of((Alt((_mutate(REFOCUS_TELESCOPE),)), RETIRE)),
                ATTACH_OR_REFOCUS,
            ),
            ("double_write", "step group 0", SCOPE, MAGNIFICATION),
            id="alternatives-of-two-one-ofs-in-one-group",
        ),
        pytest.param(
            _on_a_telescope(
                _mutate(REPAIR_TELESCOPE),
                _mutate(RETURN_TELESCOPE),
                role=Each(TELESCOPE),
            ),
            ("double_write", "step group 0", SCOPE, CONDITION),
            id="two-mutates-over-one-each-role",
        ),
    ],
)
def test_a_step_group_writing_a_pair_twice_is_refused(
    intent: Intent, names: tuple[str, ...]
) -> None:
    error = load_error(with_intents(intent))

    (failure,) = error.failures
    assert error.checks == {Check.NO_PAIR_WRITTEN_TWICE}
    assert failure.names == names


@pytest.mark.parametrize(
    "intent",
    # The synthetic pack, loaded with each, already writes one status in two
    # step groups (`REPAIR_AND_RETURN`) and in two alternatives
    # (`REPAIR_OR_RETIRE`).
    [
        pytest.param(
            Intent(
                "double_write",
                roles={
                    SCOPE: A_TELESCOPE,
                    OTHER_SCOPE: A_TELESCOPE,
                },
                steps=(
                    _mutate(REPAIR_TELESCOPE),
                    _mutate(REPAIR_TELESCOPE, OTHER_SCOPE),
                ),
            ),
            id="on-two-different-roles",
        ),
        pytest.param(
            _on_a_telescope(_mutate(REPAIR_TELESCOPE), role=Each(TELESCOPE)),
            id="one-mutate-over-an-each-role",
        ),
        pytest.param(
            _installing(ATTACH_STEP), id="an-init-linking-to-the-created-role"
        ),
    ],
)
def test_a_step_group_writing_each_pair_once_loads(intent: Intent) -> None:
    load(with_intents(intent))


@pytest.mark.parametrize(
    "intent",
    [
        pytest.param(
            _on_a_telescope(
                MutateStep(
                    INSTALL_TELESCOPE, referent=SCOPE, initiator=ASTRONOMER.name
                ),
                MutateStep(
                    INSTALL_TELESCOPE, referent=SCOPE, initiator=ASTRONOMER.name
                ),
            ),
            id="mutate-steps-naming-an-init",
        ),
        pytest.param(
            _installing(
                InitStep(
                    REPAIR_TELESCOPE,
                    creates=OTHER_SCOPE,
                    initiator=ASTRONOMER.name,
                ),
                InitStep(
                    REPAIR_TELESCOPE, creates=SPARE, initiator=ASTRONOMER.name
                ),
            ),
            id="init-steps-naming-a-mutate",
        ),
    ],
)
def test_steps_of_the_wrong_kind_are_refused_by_the_step_fit_check_only(
    intent: Intent,
) -> None:
    error = load_error(with_intents(intent))

    assert error.checks == {Check.STEP_FITS_ACTION_TYPE}


@pytest.mark.parametrize(
    "window",
    [
        pytest.param({"after": (1, 3)}, id="after-with-no-then"),
        pytest.param({"then": FORCE}, id="then-with-no-after"),
        pytest.param({"eta": (1, 10)}, id="eta-with-no-window"),
    ],
)
def test_a_malformed_window_is_refused_by_the_window_check_only(
    window: dict[str, Any],
) -> None:
    # Each step was meant for a session of its own, so the two status moves
    # are no double write.
    returned = replace(_mutate(RETURN_TELESCOPE), **window)
    intent = _on_a_telescope(_mutate(REPAIR_TELESCOPE), returned)

    error = load_error(with_intents(intent))

    assert error.checks == {Check.WINDOW_WELL_FORMED}
