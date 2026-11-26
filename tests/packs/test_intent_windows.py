from collections.abc import Sequence
from dataclasses import replace

import pytest

from mbench.packs.checks.rules import Check
from mbench.packs.declared import (
    ANY,
    DROP,
    FORCE,
    DisclosureStep,
    Each,
    EtaBounds,
    Existing,
    InitStep,
    Intent,
    MutateStep,
    Pack,
    from_value,
    live,
    of,
    value,
)
from mbench.packs.loader import load
from mbench.packs.spec import (
    Eta,
    FromValue,
    LoadedDisclosureStep,
    LoadedMutateStep,
    LoadedRole,
    Then,
    Window,
)
from tests.packs.base.behaviour import (
    INSTALL_AND_REFOCUS,
    LOGBOOK,
    REPAIR_AND_RETURN,
    REPAIR_STEP,
    RETURN_STEP,
    SCOPE,
    SEND_FOR_REPAIR,
    SYNTHETIC_PACK,
    with_intents,
)
from tests.packs.base.errors import load_error
from tests.packs.base.loaded import loaded_mutate_step
from tests.packs.base.pack import (
    ASTRONOMER,
    CAMERA,
    CONDITION,
    INSTALL_TELESCOPE,
    MIRROR_SIZE,
    OBSERVATORY,
    REFOCUS_TELESCOPE,
    REPAIR_TELESCOPE,
    RETURN_TELESCOPE,
    STARGAZER,
    TELESCOPE,
)
from tests.packs.base.samplers import (
    INSTALL_DAYS,
    INSTALLED_ON,
    drawing_the_install_day,
)
from tests.packs.base.values import OBSERVING

CAMERAS = "cameras"
SPARE = "spare"
GHOST_DAY = "ghostDay"
RETURN = (REPAIR_AND_RETURN.name, "step 1")

# An errand stating every live camera on a telescope.
INSPECT_CAMERAS = Intent(
    "inspect_cameras",
    roles={
        SCOPE: Existing(TELESCOPE),
        CAMERAS: Each(CAMERA, where=live & of(SCOPE)),
    },
    steps=(
        DisclosureStep(CAMERAS, initiator=ASTRONOMER.name, source=STARGAZER.id),
    ),
)


def _dated(*intents: Intent) -> Pack:
    """The synthetic pack with an install day, these intents added."""

    return with_intents(*intents, base=drawing_the_install_day(INSTALL_DAYS))


def _returning(
    after: tuple[int, int] | None = (1, 3),
    then: Then | None = FORCE,
    eta: EtaBounds | None = None,
) -> Intent:
    """The repair arc, its return step windowed as given."""

    returned = replace(RETURN_STEP, after=after, then=then, eta=eta)

    return replace(REPAIR_AND_RETURN, steps=(REPAIR_STEP, returned))


def _loaded_return(intent: Intent) -> LoadedMutateStep:
    """The return step of the repair arc, as the loader gives it."""

    return loaded_mutate_step(
        load(_dated(intent)).intents[intent.name].steps[1]
    )


def _repairs(
    *windows: tuple[int, int] | None, thens: Sequence[Then] = ()
) -> Intent:
    """An errand of repair steps, windowed as given, on telescopes."""

    # Each on its own telescope, so no step group writes a pair twice.
    scopes = [f"{SCOPE}_{number}" for number in range(len(windows))]
    # Each windowed step ends as `thens` says in turn, else as an option.
    windowed_thens = iter(thens)

    return Intent(
        "repeat_repair",
        roles={scope: Existing(TELESCOPE) for scope in scopes},
        steps=tuple(
            MutateStep(
                REPAIR_TELESCOPE,
                referent=scope,
                initiator=ASTRONOMER.name,
                after=after,
                then=None if after is None else next(windowed_thens, DROP),
            )
            for scope, after in zip(scopes, windows, strict=True)
        ),
    )


def test_a_forced_step_loads_with_its_window_and_eta() -> None:
    loaded = load(SYNTHETIC_PACK)

    assert loaded.intents[REPAIR_AND_RETURN.name].steps[1] == (
        LoadedMutateStep(
            RETURN_TELESCOPE,
            initiator=OBSERVATORY.name,
            referent=SCOPE,
            source=LOGBOOK,
            window=Window(1, 3, FORCE),
            eta=Eta(1, 10),
        )
    )


def test_a_dropped_step_loads_with_its_window_and_eta() -> None:
    loaded = load(SYNTHETIC_PACK)

    assert loaded.intents[INSTALL_AND_REFOCUS.name].steps[1] == (
        LoadedMutateStep(
            REFOCUS_TELESCOPE,
            initiator=ASTRONOMER.name,
            referent=SCOPE,
            window=Window(1, 2, DROP),
            eta=Eta(2, None),
        )
    )


def test_a_disclosure_step_loads_with_its_window_and_eta() -> None:
    told = DisclosureStep(
        SCOPE,
        initiator=ASTRONOMER.name,
        source=STARGAZER.id,
        after=(2, 4),
        then=DROP,
        eta=(None, 30),
    )
    intent = replace(SEND_FOR_REPAIR, steps=(*SEND_FOR_REPAIR.steps, told))

    steps = load(with_intents(intent)).intents[intent.name].steps
    assert steps[1] == LoadedDisclosureStep(
        SCOPE,
        initiator=ASTRONOMER.name,
        source=STARGAZER.id,
        window=Window(2, 4, DROP),
        eta=Eta(None, 30),
    )


@pytest.mark.parametrize(
    ("eta", "expected"),
    [
        pytest.param((None, 10), Eta(None, 10), id="only-hi"),
        pytest.param((2, None), Eta(2, None), id="only-lo"),
        pytest.param(
            (from_value(INSTALLED_ON), None),
            Eta(FromValue(INSTALLED_ON), None),
            id="lo-from-value",
        ),
        pytest.param(
            (from_value(INSTALLED_ON), 10),
            Eta(FromValue(INSTALLED_ON), 10),
            id="from-value-and-hi",
        ),
        pytest.param((None, None), None, id="no-bound-is-no-eta"),
    ],
)
def test_an_eta_loads_with_the_bounds_it_has(
    eta: EtaBounds, expected: Eta | None
) -> None:
    assert _loaded_return(_returning(eta=eta)).eta == expected


@pytest.mark.parametrize(
    ("windows", "expected"),
    [
        pytest.param([None], ((0,),), id="one-step"),
        pytest.param([None, None, None], ((0, 1, 2),), id="no-window"),
        pytest.param([None, (1, 2)], ((0,), (1,)), id="windowed-second"),
        pytest.param(
            [None, (1, 2), None, None],
            ((0,), (1, 2, 3)),
            id="unwindowed-steps-join-the-windowed-one",
        ),
        pytest.param(
            [None, None, (1, 1), None, (2, 3)],
            ((0, 1), (2, 3), (4,)),
            id="three-groups",
        ),
    ],
)
def test_step_groups_split_at_each_windowed_step(
    windows: list[tuple[int, int] | None],
    expected: tuple[tuple[int, ...], ...],
) -> None:
    intent = _repairs(*windows)

    loaded = load(with_intents(intent)).intents[intent.name]
    assert loaded.step_groups == expected


@pytest.mark.parametrize(
    ("thens", "group", "expected"),
    [
        pytest.param([FORCE, FORCE], 1, (1, 2), id="all-forced"),
        pytest.param([FORCE, FORCE], 2, (2,), id="from-a-later-group"),
        pytest.param([FORCE, DROP, FORCE], 1, (1,), id="up-to-the-drop"),
        pytest.param([DROP, FORCE], 1, (), id="starting-at-a-drop"),
        pytest.param([FORCE], 2, (), id="past-the-last-group"),
    ],
)
def test_a_forced_tail_runs_from_the_group_to_the_first_drop(
    thens: list[Then], group: int, expected: tuple[int, ...]
) -> None:
    intent = _repairs(None, *[(1, 1)] * len(thens), thens=thens)

    loaded = load(with_intents(intent)).intents[intent.name]
    assert loaded.forced_tail(group) == expected


@pytest.mark.parametrize(
    "after",
    [
        pytest.param((1, 1), id="one-session"),
        pytest.param((2, 5), id="later-and-wider"),
    ],
)
def test_a_well_formed_window_loads(after: tuple[int, int]) -> None:
    window = _loaded_return(_returning(after=after)).window

    assert window == Window(*after, FORCE)


def test_an_eta_with_no_bound_on_a_step_with_no_window_loads() -> None:
    # A refocus, as a return in the repair's session would write its status
    # twice.
    refocus = MutateStep(
        REFOCUS_TELESCOPE,
        referent=SCOPE,
        initiator=ASTRONOMER.name,
        eta=(None, None),
    )
    intent = replace(SEND_FOR_REPAIR, steps=(*SEND_FOR_REPAIR.steps, refocus))

    loaded = load(with_intents(intent)).intents[intent.name]
    step = loaded_mutate_step(loaded.steps[1])

    assert (step.window, step.eta) == (None, None)


@pytest.mark.parametrize(
    ("intent", "names"),
    [
        pytest.param(_returning(then=None), RETURN, id="after-with-no-then"),
        pytest.param(_returning(after=None), RETURN, id="then-with-no-after"),
        pytest.param(
            _returning(after=None, then=None, eta=(1, 10)),
            RETURN,
            id="eta-with-no-window",
        ),
        pytest.param(_returning(after=(0, 2)), RETURN, id="min-of-zero"),
        pytest.param(_returning(after=(3, 2)), RETURN, id="min-above-max"),
        pytest.param(
            replace(
                REPAIR_AND_RETURN,
                steps=(
                    replace(REPAIR_STEP, after=(1, 2), then=FORCE),
                    RETURN_STEP,
                ),
            ),
            (REPAIR_AND_RETURN.name, "step 0"),
            id="window-on-the-first-step",
        ),
    ],
)
def test_a_malformed_window_is_refused(
    intent: Intent, names: tuple[str, ...]
) -> None:
    error = load_error(with_intents(intent))

    (failure,) = error.failures
    assert error.checks == {Check.WINDOW_WELL_FORMED}
    assert failure.names == names


def test_from_value_on_a_created_role_reads_its_inits_type() -> None:
    refocus = replace(
        INSTALL_AND_REFOCUS.steps[1], eta=(from_value(INSTALLED_ON), None)
    )
    intent = replace(
        INSTALL_AND_REFOCUS, steps=(INSTALL_AND_REFOCUS.steps[0], refocus)
    )

    step = load(_dated(intent)).intents[intent.name].steps[1]

    assert step.eta == Eta(FromValue(INSTALLED_ON), None)


def test_from_value_on_a_role_of_any_type_reads_the_type_having_it() -> None:
    # Only a telescope has a condition, so the open role fits its steps.
    intent = replace(
        _returning(eta=(from_value(INSTALLED_ON), None)),
        roles={SCOPE: Existing(ANY, where=value(CONDITION, OBSERVING))},
    )

    step = load(_dated(intent)).intents[intent.name].steps[1]

    assert step.eta == Eta(FromValue(INSTALLED_ON), None)


def test_from_value_naming_an_undeclared_relation_is_refused() -> None:
    intent = _returning(eta=(from_value(GHOST_DAY), None))

    error = load_error(_dated(intent))

    (failure,) = error.failures
    assert error.checks == {Check.UNDECLARED_NAME}
    assert failure.names == (REPAIR_AND_RETURN.name, GHOST_DAY)


def test_from_value_naming_a_relation_not_a_day_offset_is_refused() -> None:
    intent = _returning(eta=(from_value(MIRROR_SIZE), None))

    error = load_error(_dated(intent))

    (failure,) = error.failures
    assert error.checks == {Check.ETA_READS_A_DAY_OFFSET}
    assert failure.names == (*RETURN, MIRROR_SIZE)


def test_from_value_on_an_init_step_is_refused() -> None:
    # A new telescope has no install day until the step that installs it.
    installed = InitStep(
        INSTALL_TELESCOPE,
        creates=SPARE,
        initiator=ASTRONOMER.name,
        after=(1, 2),
        then=FORCE,
        eta=(from_value(INSTALLED_ON), None),
    )
    intent = replace(REPAIR_AND_RETURN, steps=(REPAIR_STEP, installed))

    error = load_error(_dated(intent))

    (failure,) = error.failures
    assert error.checks == {Check.ETA_READS_A_DAY_OFFSET}
    assert failure.names == (*RETURN, INSTALLED_ON)


def test_an_each_role_loads_binding_every_match_with_its_filter() -> None:
    loaded = load(with_intents(INSPECT_CAMERAS))

    roles = loaded.intents[INSPECT_CAMERAS.name].roles
    cameras_filter = f"{INSPECT_CAMERAS.name}.{CAMERAS}"
    assert roles[CAMERAS] == LoadedRole(
        CAMERA, each=True, filter=cameras_filter
    )
    assert cameras_filter in loaded.role_filters


def test_an_each_role_of_any_type_is_refused() -> None:
    roles = {
        **INSPECT_CAMERAS.roles,
        CAMERAS: Each(ANY, where=live & of(SCOPE)),
    }

    error = load_error(with_intents(replace(INSPECT_CAMERAS, roles=roles)))

    (failure,) = error.failures
    assert error.checks == {Check.EACH_ROLE_HAS_A_TYPE}
    assert failure.names == (INSPECT_CAMERAS.name, CAMERAS)
