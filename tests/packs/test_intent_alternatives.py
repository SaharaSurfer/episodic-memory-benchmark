from dataclasses import replace

import pytest

from mbench.packs.checks.rules import Check
from mbench.packs.declared import (
    FORCE,
    Alt,
    DisclosureStep,
    Existing,
    InitStep,
    Intent,
    IntentStep,
    MutateStep,
    Step,
    from_value,
    one_of,
)
from mbench.packs.loader import load
from mbench.packs.spec import (
    Eta,
    Framing,
    LoadedAlt,
    LoadedInitStep,
    LoadedMutateStep,
    LoadedOneOf,
    Window,
)
from tests.packs.base.behaviour import (
    CAMERA_ROLE,
    DECISION_STEP,
    LOGBOOK,
    REPAIR_OR_RETIRE,
    REPAIR_STEP,
    RETIRE,
    RETURN_AND_ATTACH,
    SCOPE,
    SYNTHETIC_PACK,
    with_intents,
)
from tests.packs.base.errors import load_error
from tests.packs.base.pack import (
    ASTRONOMER,
    ATTACH_CAMERA,
    INSTALL_TELESCOPE,
    MOUNTED_ON,
    OBSERVATORY,
    REFOCUS_TELESCOPE,
    RETIRE_TELESCOPE,
    RETURN_TELESCOPE,
    STARGAZER,
    TELESCOPE,
)
from tests.packs.base.samplers import (
    INSTALL_DAYS,
    INSTALLED_ON,
    drawing_the_install_day,
)

GHOST = "GHOST"
SPARE = "spare"
DECISION = (REPAIR_OR_RETIRE.name, "step 1")

LOADED_RETURN = LoadedMutateStep(
    RETURN_TELESCOPE, initiator=OBSERVATORY.name, referent=SCOPE, source=LOGBOOK
)
LOADED_ATTACH = LoadedInitStep(
    ATTACH_CAMERA,
    initiator=OBSERVATORY.name,
    creates=CAMERA_ROLE,
    links={MOUNTED_ON: SCOPE},
    source=LOGBOOK,
)
LOADED_RETIRE = LoadedMutateStep(
    RETIRE_TELESCOPE, initiator=OBSERVATORY.name, referent=SCOPE, source=LOGBOOK
)

# The astronomer must refocus the telescope a session or two later.
REFOCUS_LATER = MutateStep(
    REFOCUS_TELESCOPE,
    referent=SCOPE,
    initiator=ASTRONOMER.name,
    after=(1, 2),
    then=FORCE,
)


# The telescope's retirement on its own, so a decision arc losing its retire
# alternative leaves no ActionType unused.
RETIRE_ALONE = Intent(
    "retire", roles={SCOPE: Existing(TELESCOPE)}, steps=RETIRE.steps
)


def _deciding(*steps: IntentStep) -> Intent:
    """The decision arc, these steps in place of its own."""

    return replace(REPAIR_OR_RETIRE, steps=steps)


def _decision(*alternatives: Alt) -> IntentStep:
    """The decision step, windowed as its own, with these alternatives."""

    return replace(DECISION_STEP, alternatives=alternatives)


def _ask(role: str) -> DisclosureStep:
    """The astronomer asking, in the same session, about the role's entity."""

    return DisclosureStep(role, initiator=ASTRONOMER.name, source=STARGAZER.id)


def _install(role: str) -> InitStep:
    """The astronomer installing a new telescope, named by the role."""

    return InitStep(INSTALL_TELESCOPE, creates=role, initiator=ASTRONOMER.name)


def test_a_one_of_loads_with_its_alternatives_weights_window_and_eta() -> None:
    loaded = load(SYNTHETIC_PACK)

    assert loaded.intents[REPAIR_OR_RETIRE.name].steps[1] == LoadedOneOf(
        (
            LoadedAlt((LOADED_RETURN, LOADED_ATTACH), weight=4),
            LoadedAlt((LOADED_RETIRE,), weight=1),
        ),
        window=Window(1, 3, FORCE),
        eta=Eta(1, 10),
    )


def test_a_one_of_is_one_step_so_the_steps_after_it_keep_their_numbers() -> (
    None
):
    intent = _deciding(REPAIR_STEP, DECISION_STEP, REFOCUS_LATER)

    loaded = load(with_intents(intent)).intents[intent.name]

    assert loaded.steps[2] == LoadedMutateStep(
        REFOCUS_TELESCOPE,
        initiator=ASTRONOMER.name,
        referent=SCOPE,
        window=Window(1, 2, FORCE),
    )
    assert loaded.step_groups == ((0,), (1,), (2,))


def test_a_one_of_with_no_window_joins_the_group_before_it() -> None:
    # A refocus first, as the repair would share the decision's writes of
    # the status.
    intent = _deciding(
        replace(REFOCUS_LATER, after=None, then=None),
        replace(DECISION_STEP, after=None, then=None, eta=None),
    )

    loaded = load(with_intents(intent)).intents[intent.name]

    assert loaded.step_groups == ((0, 1),)


def test_a_check_names_a_step_after_a_one_of_by_its_top_level_number() -> None:
    intent = _deciding(
        REPAIR_STEP, DECISION_STEP, replace(REFOCUS_LATER, then=None)
    )

    error = load_error(with_intents(intent))

    (failure,) = error.failures
    assert error.checks == {Check.WINDOW_WELL_FORMED}
    assert failure.names == (REPAIR_OR_RETIRE.name, "step 2")


def test_the_framing_lists_hold_the_framings_of_steps_in_alternatives() -> None:
    # The astronomer logging the camera is a framing no other step gives, so
    # each alternative shows its own: the first by it, the second by retiring.
    returning, attaching = RETURN_AND_ATTACH.steps
    logged_by_astronomer = replace(attaching, initiator=ASTRONOMER.name)
    decision = replace(
        DECISION_STEP,
        alternatives=(Alt((returning, logged_by_astronomer)), RETIRE),
    )

    loaded = load(with_intents(_deciding(REPAIR_STEP, decision)))

    assert Framing(ASTRONOMER.name, LOGBOOK) in loaded.framings[ATTACH_CAMERA]
    assert loaded.framings[RETIRE_TELESCOPE] == (
        Framing(OBSERVATORY.name, LOGBOOK),
    )


@pytest.mark.parametrize(
    ("alternatives", "names"),
    [
        pytest.param(
            (
                RETURN_AND_ATTACH,
                Alt((replace(RETIRE.steps[0], after=(1, 2), then=FORCE),)),
            ),
            (*DECISION, "alternative 1", "step 0"),
            id="window",
        ),
        pytest.param(
            (
                Alt(
                    (
                        RETURN_AND_ATTACH.steps[0],
                        replace(RETURN_AND_ATTACH.steps[1], eta=(None, 5)),
                    )
                ),
                RETIRE,
            ),
            (*DECISION, "alternative 0", "step 1"),
            id="eta",
        ),
    ],
)
def test_a_step_in_an_alternative_with_its_own_window_or_eta_is_refused(
    alternatives: tuple[Alt, ...], names: tuple[str, ...]
) -> None:
    decision = replace(DECISION_STEP, alternatives=alternatives)

    error = load_error(with_intents(_deciding(REPAIR_STEP, decision)))

    (failure,) = error.failures
    assert error.checks == {Check.WINDOW_WELL_FORMED}
    assert failure.names == names


def test_a_one_of_with_a_from_value_eta_is_refused() -> None:
    # A `one_of` acts on no one role, so it has no referent to read from.
    decision = replace(DECISION_STEP, eta=(from_value(INSTALLED_ON), None))

    error = load_error(with_intents(_deciding(REPAIR_STEP, decision)))

    (failure,) = error.failures
    assert error.checks == {Check.ETA_READS_A_DAY_OFFSET}
    assert failure.names == (*DECISION, INSTALLED_ON)


def test_from_value_on_a_role_created_in_an_alternative_reads_its_type() -> (
    None
):
    # The camera has no install day, though the telescope it is made on has.
    asked = replace(
        _ask(CAMERA_ROLE),
        after=(1, 2),
        then=FORCE,
        eta=(from_value(INSTALLED_ON), None),
    )
    intent = _deciding(REPAIR_STEP, DECISION_STEP, asked)
    pack = with_intents(intent, base=drawing_the_install_day(INSTALL_DAYS))

    error = load_error(pack)

    (failure,) = error.failures
    assert error.checks == {Check.UNDECLARED_NAME}
    assert failure.names == (intent.name, INSTALLED_ON)


@pytest.mark.parametrize(
    ("decision", "names"),
    [
        pytest.param(_decision(), DECISION, id="no-alternative"),
        pytest.param(
            _decision(RETURN_AND_ATTACH, Alt(())),
            (*DECISION, "alternative 1"),
            id="an-alternative-with-no-step",
        ),
        pytest.param(
            _decision(RETURN_AND_ATTACH, replace(RETIRE, weight=0)),
            (*DECISION, "alternative 1"),
            id="weight-of-zero",
        ),
        pytest.param(
            _decision(replace(RETURN_AND_ATTACH, weight=-2), RETIRE),
            (*DECISION, "alternative 0"),
            id="negative-weight",
        ),
    ],
)
def test_a_malformed_one_of_is_refused(
    decision: IntentStep, names: tuple[str, ...]
) -> None:
    intent = _deciding(REPAIR_STEP, decision)

    error = load_error(with_intents(intent, RETIRE_ALONE))

    (failure,) = error.failures
    assert error.checks == {Check.ONE_OF_WELL_FORMED}
    assert failure.names == names


@pytest.mark.parametrize(
    ("step", "missing"),
    [
        pytest.param(
            replace(RETIRE.steps[0], initiator=GHOST), GHOST, id="actor"
        ),
        pytest.param(
            replace(RETIRE.steps[0], source=GHOST), GHOST, id="source"
        ),
        pytest.param(_ask(GHOST), GHOST, id="role"),
        pytest.param(
            InitStep(
                ATTACH_CAMERA,
                creates=CAMERA_ROLE,
                links={GHOST: SCOPE},
                initiator=OBSERVATORY.name,
            ),
            GHOST,
            id="link",
        ),
    ],
)
def test_an_undeclared_name_inside_an_alternative_is_refused(
    step: Step, missing: str
) -> None:
    decision = replace(
        DECISION_STEP, alternatives=(RETURN_AND_ATTACH, Alt((step,)))
    )

    error = load_error(with_intents(_deciding(REPAIR_STEP, decision)))

    (failure,) = error.failures
    assert error.checks == {Check.UNDECLARED_NAME}
    assert failure.names == (REPAIR_OR_RETIRE.name, missing)


def test_a_role_created_in_one_alternative_of_an_earlier_one_of_passes() -> (
    None
):
    later = replace(_ask(CAMERA_ROLE), after=(1, 2), then=FORCE)
    intent = _deciding(REPAIR_STEP, DECISION_STEP, later)

    assert intent.name in load(with_intents(intent)).intents


def test_a_role_created_earlier_in_the_same_alternative_passes() -> None:
    # The camera's own step, after the one attaching it.
    alternative = Alt((*RETURN_AND_ATTACH.steps, _ask(CAMERA_ROLE)))
    decision = replace(DECISION_STEP, alternatives=(alternative, RETIRE))

    intent = _deciding(REPAIR_STEP, decision)

    assert intent.name in load(with_intents(intent)).intents


def test_a_role_created_in_every_alternative_is_declared_once() -> None:
    both = one_of((Alt((_install(SPARE),)), Alt((_install(SPARE),))))
    intent = Intent("install_one_of_two", roles={}, steps=(both, _ask(SPARE)))

    assert intent.name in load(with_intents(intent)).intents


def test_a_role_created_twice_in_one_alternative_is_declared_twice() -> None:
    twice = one_of((Alt((_install(SPARE), _install(SPARE))),))
    intent = Intent("install_twice", roles={}, steps=(twice,))

    error = load_error(with_intents(intent))

    (failure,) = error.failures
    assert error.checks == {Check.ONE_DECLARATION_PER_ROLE}
    assert failure.names == (intent.name, SPARE)


@pytest.mark.parametrize(
    ("steps", "place"),
    [
        pytest.param(
            (_ask(SPARE), _install(SPARE)),
            ("step 0",),
            id="created-by-a-later-step",
        ),
        pytest.param(
            (_ask(SPARE), one_of((Alt((_install(SPARE),)),))),
            ("step 0",),
            id="created-by-a-later-one-of",
        ),
        pytest.param(
            (one_of((Alt((_install(SPARE),)), Alt((_ask(SPARE),)))),),
            ("step 0", "alternative 1", "step 0"),
            id="created-by-no-earlier-step-only-a-sibling-alternative",
        ),
        pytest.param(
            (one_of((Alt((_ask(SPARE), _install(SPARE))),)),),
            ("step 0", "alternative 0", "step 0"),
            id="created-later-in-the-same-alternative",
        ),
    ],
)
def test_a_step_using_a_role_no_earlier_step_creates_is_refused(
    steps: tuple[IntentStep, ...], place: tuple[str, ...]
) -> None:
    intent = Intent("use_before_install", roles={}, steps=steps)

    error = load_error(with_intents(intent))

    (failure,) = error.failures
    assert error.checks == {Check.CREATED_BEFORE_USE}
    assert failure.names == (intent.name, *place, SPARE)
