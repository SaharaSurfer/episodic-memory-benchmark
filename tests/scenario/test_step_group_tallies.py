from dataclasses import replace

from mbench.packs.declared import EventStep, Existing, Intent
from mbench.scenario.report import GroupTally
from tests.packs.base.behaviour import (
    CAMERA_ROLE,
    INSTALL,
    INSTALL_AND_ATTACH,
    INSTALL_AND_REFOCUS,
    REPAIR_AND_RETURN,
    REPAIR_STEP,
    RETURN_STEP,
    SCOPE,
    SYNTHETIC_PACK,
    with_intents,
)
from tests.packs.base.pack import (
    ASTRONOMER,
    ATTACH_CAMERA,
    INSTALL_TELESCOPE,
    MOUNTED_ON,
    TELESCOPE,
)
from tests.scenario.scripted import (
    WIDE,
    Due,
    First,
    generate_in_band,
    uncapped,
)

# A one-session errand of 9 disclosures: a telescope with a camera on it.
INSTALL_WITH_CAMERA = Intent(
    "install_with_camera",
    roles={},
    steps=(
        EventStep(INSTALL_TELESCOPE, creates=SCOPE, initiator=ASTRONOMER.name),
        EventStep(
            ATTACH_CAMERA,
            creates=CAMERA_ROLE,
            links={MOUNTED_ON: SCOPE},
            initiator=ASTRONOMER.name,
        ),
    ),
)

# The telescope must come back exactly two sessions on, so its return is
# forced in its window's one session and never offered as due.
REPAIR_AND_RETURN_IN_TWO = Intent(
    "repair_and_return_in_two",
    roles={SCOPE: Existing(TELESCOPE)},
    steps=(REPAIR_STEP, replace(RETURN_STEP, after=(2, 2))),
)

PACK = uncapped(with_intents(INSTALL_WITH_CAMERA, REPAIR_AND_RETURN_IN_TWO))


def test_a_started_intent_counts_its_dry_runs_offers_and_run() -> None:
    # One offer of the install, picked; nothing is offered after it.
    report = generate_in_band([INSTALL.name], PACK, (6, 9)).report

    assert report.step_groups[(INSTALL.name, 0)] == GroupTally(
        tried=1, passed=1, offered=1, ran=1
    )


def test_a_passing_group_too_long_for_the_band_is_never_offered() -> None:
    # Its 9 disclosures reach the band's upper edge in every session.
    report = generate_in_band(
        [INSTALL.name, INSTALL.name], PACK, (6, 9), num_sessions=2
    ).report

    assert report.step_groups[(INSTALL_WITH_CAMERA.name, 0)] == GroupTally(
        tried=2, passed=2, offered=0, ran=0
    )


def test_a_refused_dry_run_is_tried_but_not_passed() -> None:
    # Three telescopes take every mount code, so the fourth is refused.
    report = generate_in_band(
        [INSTALL.name] * 3, PACK, (6, 7), num_sessions=4
    ).report

    assert report.step_groups[(INSTALL.name, 0)] == GroupTally(
        tried=4, passed=3, offered=3, ran=3
    )


def test_a_due_step_group_is_tallied_under_its_windowed_step() -> None:
    # The repair starts a session after the install, and the return falls
    # due a session after the repair and is picked then.
    script = [
        INSTALL.name,
        None,
        First(REPAIR_AND_RETURN.name),
        None,
        Due(REPAIR_AND_RETURN.name),
    ]
    report = generate_in_band(
        script, uncapped(SYNTHETIC_PACK), WIDE, num_sessions=3
    ).report

    tally = report.step_groups[(REPAIR_AND_RETURN.name, 1)]
    assert (tally.passed, tally.offered, tally.ran) == (1, 1, 1)


def test_a_forced_step_group_runs_without_being_offered() -> None:
    # Session 1 installs, session 2 starts the repair, session 4 forces
    # the return.
    script = [INSTALL.name, None, First(REPAIR_AND_RETURN_IN_TWO.name), None]
    report = generate_in_band(script, PACK, WIDE, num_sessions=4).report

    tally = report.step_groups[(REPAIR_AND_RETURN_IN_TWO.name, 1)]
    assert (tally.offered, tally.ran) == (0, 1)


def test_only_the_intents_tried_have_a_tally() -> None:
    report = generate_in_band([None], PACK, (6, 9)).report

    # The repairs need a telescope, and none exists to bind theirs to.
    assert set(report.step_groups) == {
        (INSTALL.name, 0),
        (INSTALL_WITH_CAMERA.name, 0),
        (INSTALL_AND_REFOCUS.name, 0),
        (INSTALL_AND_ATTACH.name, 0),
    }
