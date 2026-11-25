from dataclasses import replace

import pytest

from mbench.core.legality.predicate import Refusal
from mbench.core.records.commands import InitCommand
from mbench.core.records.log import Log
from mbench.packs.declared import (
    DROP,
    FORCE,
    EventStep,
    Existing,
    Intent,
    Unchecked,
    live,
    unchecked,
)
from mbench.packs.spec import Then
from mbench.scenario.report import ArcOutcome, ArcStepReport
from tests.packs.base.behaviour import (
    ATTACH,
    CAMERA_ROLE,
    INSTALL,
    INSTALL_AND_ATTACH,
    LOGBOOK,
    RETIRE_LIVE,
    SCOPE,
    ungated_cameras,
    with_intents,
)
from tests.packs.base.pack import (
    ASTRONOMER,
    ATTACH_CAMERA,
    INSTALL_TELESCOPE,
    MOUNTED_ON,
    OBSERVATORY,
    RETIRE_TELESCOPE,
    TELESCOPE,
)
from tests.scenario.scripted import (
    WIDE,
    Due,
    First,
    Generated,
    Wish,
    created,
    due_sessions,
    generate_in_band,
    uncapped,
)


def _attach(scope: str | Unchecked) -> EventStep:
    """The astronomer mounts a camera on the telescope the link names."""

    return EventStep(
        ATTACH_CAMERA,
        creates=CAMERA_ROLE,
        links={MOUNTED_ON: scope},
        initiator=ASTRONOMER.name,
    )


# A camera on a live telescope, its link opting out of the role's filter.
ATTACH_UNCHECKED = Intent(
    "attach_unchecked",
    roles={SCOPE: Existing(TELESCOPE, where=live)},
    steps=(_attach(unchecked(SCOPE)),),
)


def _retire_and_mount(name: str, link: str | Unchecked) -> Intent:
    """Retire a live telescope, and mount a camera on it in the same group."""

    # An intent that moves its own endpoint before linking to it: the
    # filter it bound by no longer passes at the INIT.
    return Intent(
        name,
        roles={SCOPE: Existing(TELESCOPE, where=live)},
        steps=(
            EventStep(
                RETIRE_TELESCOPE,
                referent=SCOPE,
                initiator=OBSERVATORY.name,
                source=LOGBOOK,
            ),
            _attach(link),
        ),
    )


# It changes its own endpoint first, so it opts out.
RETIRE_AND_MOUNT = _retire_and_mount("retire_and_mount", unchecked(SCOPE))
# The same still naming the filter, which its INIT can never pass.
RETIRE_AND_MOUNT_CHECKED = _retire_and_mount("retire_and_mount_checked", SCOPE)

# Uncapped, so a low drawn cap can't cut a script short.
PACK = uncapped(
    ungated_cameras(
        with_intents(
            ATTACH_UNCHECKED, RETIRE_AND_MOUNT, RETIRE_AND_MOUNT_CHECKED
        )
    )
)


def _generate(script: list[Wish], num_sessions: int) -> Generated:
    """Generate on the filters' pack, every session in the wide band."""

    return generate_in_band(script, PACK, WIDE, num_sessions)


def _camera_inits(base_log: Log) -> list[InitCommand]:
    """The commands that mounted a camera, in log order."""

    return [
        accepted.command
        for accepted in base_log.accepted
        if isinstance(accepted.command, InitCommand)
        and accepted.command.action_type == ATTACH_CAMERA
    ]


@pytest.mark.parametrize(
    ("intent", "filters"),
    [
        (ATTACH.name, {MOUNTED_ON: f"{ATTACH.name}.{SCOPE}"}),
        (ATTACH_UNCHECKED.name, {}),
    ],
)
def test_a_start_steps_init_names_the_filters_of_its_links_roles(
    intent: str, filters: dict[str, str]
) -> None:
    generated = _generate([INSTALL.name, First(intent), None], num_sessions=1)

    (camera,) = _camera_inits(generated.base_log)
    assert camera.filters == filters


@pytest.mark.parametrize("then", [FORCE, DROP])
def test_a_due_init_whose_endpoint_closed_meanwhile_ends_its_arc(
    then: Then,
) -> None:
    # An obligation and an option end alike.
    install, attach = INSTALL_AND_ATTACH.steps
    assert isinstance(attach, EventStep)
    arc = replace(
        INSTALL_AND_ATTACH, steps=(install, replace(attach, then=then))
    )
    pack = uncapped(ungated_cameras(with_intents(RETIRE_LIVE, arc)))

    # The arc's telescope is installed in session 1. In session 2, the
    # first of the camera's window, another intent retires it first.
    generated = generate_in_band(
        [INSTALL_AND_ATTACH.name, None, First(RETIRE_LIVE.name), None, None],
        pack,
        WIDE,
        num_sessions=3,
    )

    # Offered before the retirement, and never again after it.
    assert due_sessions(generated, INSTALL_AND_ATTACH.name) == {2}
    assert generated.report.arc_steps == (
        ArcStepReport(
            INSTALL_AND_ATTACH.name,
            1,
            step=1,
            outcome=ArcOutcome.DROPPED,
            gap=1,
            reason=Refusal.ENDPOINT_FILTER_FAILED,
        ),
    )
    assert not created(generated.base_log, ATTACH_CAMERA)


def test_a_due_init_whose_endpoint_is_still_live_creates_its_entity() -> None:
    generated = _generate(
        [INSTALL_AND_ATTACH.name, None, Due(INSTALL_AND_ATTACH.name), None],
        num_sessions=2,
    )

    (camera,) = _camera_inits(generated.base_log)
    assert camera.filters == {MOUNTED_ON: f"{INSTALL_AND_ATTACH.name}.{SCOPE}"}


def test_an_intent_changing_its_own_endpoint_runs_once_it_opts_out() -> None:
    # Installed in session 1, as retiring it then would write its condition
    # twice in one session.
    generated = _generate(
        [INSTALL.name, None, First(RETIRE_AND_MOUNT.name), None],
        num_sessions=2,
    )

    (telescope,) = created(generated.base_log, INSTALL_TELESCOPE)
    (camera,) = _camera_inits(generated.base_log)
    assert camera.links == {MOUNTED_ON: telescope.new_id}
    assert camera.filters == {}
    # Naming the filter, the same intent is refused.
    assert (
        RETIRE_AND_MOUNT_CHECKED.name,
        Refusal.ENDPOINT_FILTER_FAILED,
    ) in generated.report.refusals
