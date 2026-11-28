from collections.abc import Iterable

from mbench.core.records.commands import ReadCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import (
    READ,
    AcceptedCommand,
    Disclosure,
    IntentStep,
    Link,
    Log,
    SessionRow,
)
from mbench.core.step_groups import RecordSeqs, boundaries, record_seqs
from mbench.packs.declared import DROP, InitStep, Intent, MutateStep
from tests.packs.base.behaviour import (
    CAMERA_ROLE,
    INSTALL,
    INSTALL_STEP,
    LOGBOOK,
    SCOPE,
    with_intents,
)
from tests.packs.base.pack import (
    ASTRONOMER,
    ATTACH_CAMERA,
    MOUNTED_ON,
    REFOCUS_TELESCOPE,
)
from tests.scenario.scripted import WIDE, generate_in_band, uncapped

# Steps 0 and 1 land in one session, step 2 in a later one.
INSTALL_ATTACH_REFOCUS = Intent(
    "install_attach_refocus",
    roles={},
    steps=(
        INSTALL_STEP,
        InitStep(
            ATTACH_CAMERA,
            creates=CAMERA_ROLE,
            links={MOUNTED_ON: SCOPE},
            initiator=ASTRONOMER.name,
        ),
        MutateStep(
            REFOCUS_TELESCOPE,
            referent=SCOPE,
            initiator=ASTRONOMER.name,
            after=(1, 2),
            then=DROP,
        ),
    ),
)

PACK = uncapped(with_intents(INSTALL_ATTACH_REFOCUS))


def _step(step: int, instance: int = 1) -> IntentStep:
    """A step of the intent, in the given instance."""

    return IntentStep(INSTALL_ATTACH_REFOCUS.name, step, instance)


def _accepted(
    session: int, size: int, step: IntentStep | None = None
) -> AcceptedCommand:
    """A command producing `size` records, from the intent step if any."""

    # Boundaries read only a record's session and how many there are, so
    # what each one discloses is arbitrary.
    scope = NodeId("scope")
    disclosures = tuple(
        Disclosure(
            session,
            LOGBOOK,
            READ,
            ASTRONOMER.name,
            scope,
            MOUNTED_ON,
            Link(scope),
            NodeId(f"node{number}"),
        )
        for number in range(size)
    )

    return AcceptedCommand(
        ReadCommand(session, ASTRONOMER.name, LOGBOOK, scope),
        disclosures,
        step,
    )


def _log(accepted: Iterable[AcceptedCommand], sessions: int = 1) -> Log:
    """A log of the commands, with a row for each of its sessions."""

    rows = {index: SessionRow(index) for index in range(1, sessions + 1)}

    return Log(sessions=rows).append(accepted)


def test_a_step_group_spanning_two_steps_has_no_boundary_inside() -> None:
    log = _log([_accepted(1, 1, _step(0)), _accepted(1, 1, _step(1))])

    assert boundaries(log, PACK) == {1: (-1, 1)}


def test_two_step_groups_of_one_instance_have_a_boundary_between() -> None:
    # The backbone runs them sessions apart; an injected arc need not.
    log = _log([_accepted(1, 1, _step(1)), _accepted(1, 1, _step(2))])

    assert boundaries(log, PACK) == {1: (-1, 0, 1)}


def test_two_instances_of_one_intent_have_a_boundary_between() -> None:
    log = _log([_accepted(1, 1, _step(0)), _accepted(1, 1, _step(1, 2))])

    assert boundaries(log, PACK) == {1: (-1, 0, 1)}


def test_a_command_from_no_intent_step_is_a_step_group_alone() -> None:
    # Between steps 0 and 1, which would otherwise be one group.
    log = _log(
        [
            _accepted(1, 1, _step(0)),
            _accepted(1, 1),
            _accepted(1, 1),
            _accepted(1, 1, _step(1)),
        ]
    )

    assert boundaries(log, PACK) == {1: (-1, 0, 1, 2, 3)}


def test_a_command_with_no_record_ends_the_step_group_before_it() -> None:
    # A READ of an entity holding no values writes nothing.
    log = _log(
        [
            _accepted(1, 1, _step(0)),
            _accepted(1, 0, _step(1)),
            _accepted(1, 1, _step(1)),
        ]
    )

    assert boundaries(log, PACK) == {1: (-1, 0, 1)}


def test_a_boundary_follows_the_last_record_of_its_step_group() -> None:
    log = _log([_accepted(1, 3, _step(0)), _accepted(1, 2, _step(2))])

    assert boundaries(log, PACK) == {1: (-1, 2, 4)}


def test_records_are_counted_from_zero_in_each_session() -> None:
    log = _log(
        [_accepted(1, 3, _step(0)), _accepted(2, 2, _step(2))], sessions=2
    )

    assert boundaries(log, PACK) == {1: (-1, 2), 2: (-1, 1)}


def test_a_session_with_no_record_still_has_its_start() -> None:
    log = _log([_accepted(1, 1, _step(0))], sessions=2)

    assert boundaries(log, PACK) == {1: (-1, 0), 2: (-1,)}


def test_generated_step_groups_each_have_a_boundary_after_them() -> None:
    script = [INSTALL_ATTACH_REFOCUS.name, INSTALL.name, None]
    base_log = generate_in_band(script, PACK, WIDE).base_log

    # Two INITs of one step group, then the install's INIT alone.
    sizes = [len(accepted.records) for accepted in base_log.accepted]
    assert len(sizes) == 3
    assert boundaries(base_log, PACK) == {
        1: (-1, sizes[0] + sizes[1] - 1, sum(sizes) - 1)
    }


def test_each_command_has_the_seqs_of_its_first_and_last_record() -> None:
    log = _log([_accepted(1, 3), _accepted(2, 1), _accepted(1, 2)], sessions=2)

    assert record_seqs(log) == (
        RecordSeqs(1, 0, 2),
        RecordSeqs(2, 0, 0),
        RecordSeqs(1, 3, 4),
    )


def test_a_command_with_no_record_has_no_seqs() -> None:
    log = _log([_accepted(1, 1), _accepted(1, 0), _accepted(1, 1)])

    assert record_seqs(log) == (RecordSeqs(1, 0, 0), None, RecordSeqs(1, 1, 1))
