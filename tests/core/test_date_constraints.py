from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from decimal import Decimal

import pytest

from mbench.core.dates import (
    DateConstraint,
    LogBounds,
    PlannedStep,
    feasible,
    log_constraints,
    planned_constraints,
)
from mbench.core.log_builder import LogBuilder
from mbench.core.records.commands import InitCommand, MutateCommand, ReadCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import AcceptedCommand, InitEvent, IntentStep, Log
from mbench.core.values.day_offset import DayOffset
from mbench.core.values.factory import Factory
from mbench.core.values.samplers import Choice
from mbench.packs.declared import (
    DROP,
    DisclosureStep,
    EtaBounds,
    Intent,
    MutateStep,
    Rel,
    Step,
    from_value,
)
from mbench.packs.loader import load
from mbench.packs.spec import Eta, FromValue, LoadedPack
from tests.packs.base.behaviour import (
    INSTALL_STEP,
    LOGBOOK,
    REPAIR_AND_RETURN,
    REPAIR_OR_RETIRE,
    REPAIR_STEP,
    RETURN_STEP,
    SCOPE,
    with_intents,
)
from tests.packs.base.pack import (
    ASTRONOMER,
    ATTACH_CAMERA,
    INSTALL_TELESCOPE,
    MOUNTED_ON,
    OBSERVATORY,
    REFOCUS_TELESCOPE,
    REPAIR_TELESCOPE,
    RETURN_TELESCOPE,
)
from tests.packs.base.samplers import (
    INSTALLED_ON,
    drawing_a_camera_relation,
    drawing_the_install_day,
)

ATTACHED_ON = "attachedOn"


def _constraints(log: Log, pack: LoadedPack) -> Counter[DateConstraint]:
    """The log's constraints, in no order: the feasibility test reads none."""

    return Counter(log_constraints(log, pack))


def _gaps_and(
    num_sessions: int, *bounds: DateConstraint
) -> Counter[DateConstraint]:
    """The gaps between the first sessions, and these bounds."""

    gaps = (
        DateConstraint(session, session + 1, lower=1)
        for session in range(1, num_sessions)
    )

    return Counter([*gaps, *bounds])


def _steps(intent: Intent, instance: int = 1) -> tuple[IntentStep, ...]:
    """Every step of one instance of the intent, in order."""

    return tuple(
        IntentStep(intent.name, step, instance)
        for step in range(len(intent.steps))
    )


def _refocus(eta: EtaBounds) -> MutateStep:
    """A refocus of the telescope, an option with this ETA."""

    return MutateStep(
        REFOCUS_TELESCOPE,
        referent=SCOPE,
        initiator=ASTRONOMER.name,
        after=(1, 2),
        then=DROP,
        eta=eta,
    )


def _read(eta: EtaBounds) -> DisclosureStep:
    """A READ of the telescope, an option with this ETA."""

    return DisclosureStep(
        SCOPE,
        initiator=OBSERVATORY.name,
        source=LOGBOOK,
        after=(1, 2),
        then=DROP,
        eta=eta,
    )


def _with_install_day(intent: Intent, install_day: int) -> LoadedPack:
    """The synthetic pack with this intent, every telescope's day fixed."""

    days = Choice((DayOffset(Decimal(install_day)),))

    return load(with_intents(intent, base=drawing_the_install_day(days)))


def _returning_within(eta: EtaBounds) -> LoadedPack:
    """The synthetic pack, its telescopes returned from repair within eta."""

    # DROP, so the load check places the return at its window's first
    # session, where a two-day hi still fits.
    returned = replace(RETURN_STEP, then=DROP, eta=eta)
    intent = replace(REPAIR_AND_RETURN, steps=(REPAIR_STEP, returned))

    return load(with_intents(intent))


def _refocused_after_repair(install_day: int) -> LoadedPack:
    """The synthetic pack, a repaired telescope refocused after its day."""

    refocus = _refocus((from_value(INSTALLED_ON), 4))
    intent = replace(REPAIR_AND_RETURN, steps=(REPAIR_STEP, refocus))

    return _with_install_day(intent, install_day)


def _cameras_attached_on(day: int) -> LoadedPack:
    """The synthetic pack, a camera's attach day drawn as this offset."""

    days = Choice((DayOffset(Decimal(day)),))
    base = drawing_a_camera_relation(ATTACHED_ON, Rel(DayOffset), days)

    return load(with_intents(base=base))


SYNTHETIC = load(with_intents())


class _Writer:
    """A log written by hand, one committed command at a time."""

    def __init__(self, pack: LoadedPack) -> None:
        self._builder = LogBuilder(pack, id_seed=0)
        self._factory = Factory(seed=0, pack=pack)

    @property
    def log(self) -> Log:
        return self._builder.log

    def install(self, session: int, step: IntentStep | None = None) -> NodeId:
        command = InitCommand(
            session, ASTRONOMER.name, INSTALL_TELESCOPE, writes={}
        )
        (event, *_) = self._commit(command, step).records
        assert isinstance(event, InitEvent)

        return event.new_id

    def attach(
        self, scope: NodeId, session: int, step: IntentStep | None = None
    ) -> None:
        command = InitCommand(
            session,
            ASTRONOMER.name,
            ATTACH_CAMERA,
            writes={},
            links={MOUNTED_ON: scope},
        )
        self._commit(command, step)

    def repair(
        self, scope: NodeId, session: int, step: IntentStep | None = None
    ) -> None:
        command = MutateCommand(
            session, ASTRONOMER.name, REPAIR_TELESCOPE, referent=scope
        )
        self._commit(command, step)

    def return_from_repair(
        self, scope: NodeId, session: int, step: IntentStep | None = None
    ) -> None:
        command = MutateCommand(
            session,
            OBSERVATORY.name,
            RETURN_TELESCOPE,
            referent=scope,
            source=LOGBOOK,
        )
        self._commit(command, step)

    def refocus(
        self, scope: NodeId, session: int, step: IntentStep | None = None
    ) -> None:
        command = MutateCommand(
            session, ASTRONOMER.name, REFOCUS_TELESCOPE, referent=scope
        )
        self._commit(command, step)

    def read(
        self, scope: NodeId, session: int, step: IntentStep | None = None
    ) -> None:
        command = ReadCommand(
            session, OBSERVATORY.name, source=LOGBOOK, entity=scope
        )
        self._commit(command, step)

    def _commit(
        self,
        command: InitCommand | MutateCommand | ReadCommand,
        step: IntentStep | None,
    ) -> AcceptedCommand:
        run = self._builder.dry_run()
        # A READ writes nothing, so it has no values to fill.
        outcome = (
            run.decide(command, step)
            if isinstance(command, ReadCommand)
            else run.fill_and_decide(command, self._factory, step)
        )
        assert isinstance(outcome, AcceptedCommand), outcome
        self._builder.commit(run)

        return outcome


def _repaired_and_returned(
    pack: LoadedPack, repaired_in: int, returned_in: int
) -> Log:
    """A telescope sent for repair and brought back, as one intent's arc."""

    writer = _Writer(pack)
    repair, returned = _steps(REPAIR_AND_RETURN)
    scope = writer.install(1)

    writer.repair(scope, repaired_in, repair)
    writer.return_from_repair(scope, returned_in, returned)

    return writer.log


def test_an_empty_log_has_no_constraints() -> None:
    assert log_constraints(Log(), SYNTHETIC) == []


def test_a_log_with_no_intent_steps_gives_only_the_gaps() -> None:
    writer = _Writer(SYNTHETIC)
    scope = writer.install(1)
    writer.repair(scope, 2)
    writer.return_from_repair(scope, 3)

    assert _constraints(writer.log, SYNTHETIC) == Counter(
        [
            DateConstraint(1, 2, lower=1),
            DateConstraint(2, 3, lower=1),
        ]
    )


def test_the_gaps_cover_a_session_with_no_commands() -> None:
    writer = _Writer(SYNTHETIC)
    scope = writer.install(1)

    writer.repair(scope, 3)

    assert _constraints(writer.log, SYNTHETIC) == _gaps_and(3)


@pytest.mark.parametrize(
    ("eta", "lower", "upper"),
    [
        pytest.param((1, 10), 1, 10, id="both-bounds"),
        pytest.param((4, None), 4, None, id="no-hi"),
        # The gaps already order the sessions, so no lo is a bound of 0.
        pytest.param((None, 6), 0, 6, id="no-lo"),
    ],
)
def test_an_eta_step_bounds_the_gap_from_its_previous_step(
    eta: EtaBounds, lower: int, upper: int | None
) -> None:
    pack = _returning_within(eta)

    log = _repaired_and_returned(pack, repaired_in=2, returned_in=4)

    assert _constraints(log, pack) == _gaps_and(
        4, DateConstraint(2, 4, lower=lower, upper=upper)
    )


def test_an_eta_with_neither_bound_adds_nothing() -> None:
    pack = _returning_within((None, None))

    log = _repaired_and_returned(pack, repaired_in=2, returned_in=4)

    assert _constraints(log, pack) == _gaps_and(4)


@pytest.mark.parametrize(
    ("step", "act"),
    [
        pytest.param(
            _refocus((from_value(INSTALLED_ON), None)),
            _Writer.refocus,
            id="mutate-referent",
        ),
        pytest.param(
            _read((from_value(INSTALLED_ON), None)),
            _Writer.read,
            id="read-entity",
        ),
    ],
)
def test_a_from_value_lo_is_the_day_offset_of_the_entity_acted_on_or_stated(
    step: Step,
    act: Callable[[_Writer, NodeId, int, IntentStep], None],
) -> None:
    # Negative, so the bound is shown to be passed on as written.
    intent = Intent("install_then_act", roles={}, steps=(INSTALL_STEP, step))
    pack = _with_install_day(intent, -4)
    writer = _Writer(pack)
    install, acted = _steps(intent)

    scope = writer.install(1, install)
    act(writer, scope, 2, acted)

    assert _constraints(writer.log, pack) == _gaps_and(
        2, DateConstraint(1, 2, lower=-4)
    )


def test_a_from_value_lo_counts_from_the_session_that_wrote_it() -> None:
    # Installed outside the intent, so the install day was written two
    # sessions before the repair the refocus follows.
    pack = _refocused_after_repair(5)
    writer = _Writer(pack)
    repair, refocus = _steps(REPAIR_AND_RETURN)
    scope = writer.install(1)
    writer.repair(scope, 3, repair)

    writer.refocus(scope, 4, refocus)

    assert _constraints(writer.log, pack) == _gaps_and(
        4,
        DateConstraint(1, 4, lower=5),
        DateConstraint(3, 4, lower=0, upper=4),
    )


def test_a_from_value_lo_with_no_day_offset_to_read_is_a_caller_bug() -> None:
    # Written on a pack whose telescopes have no install day.
    writer = _Writer(SYNTHETIC)
    repair, refocus = _steps(REPAIR_AND_RETURN)
    scope = writer.install(1)
    writer.repair(scope, 2, repair)
    writer.refocus(scope, 3, refocus)

    with pytest.raises(ValueError, match=INSTALLED_ON):
        log_constraints(writer.log, _refocused_after_repair(5))


def test_a_one_of_steps_eta_is_read_from_the_one_of_once() -> None:
    # Both commands of the drawn alternative are one step of the intent.
    writer = _Writer(SYNTHETIC)
    repair, decision = _steps(REPAIR_OR_RETIRE)
    scope = writer.install(1)

    writer.repair(scope, 2, repair)
    writer.return_from_repair(scope, 3, decision)
    writer.attach(scope, 3, decision)

    assert _constraints(writer.log, SYNTHETIC) == _gaps_and(
        3, DateConstraint(2, 3, lower=1, upper=10)
    )


def test_two_instances_of_one_intent_are_kept_apart() -> None:
    writer = _Writer(SYNTHETIC)
    first, second = writer.install(1), writer.install(1)
    first_repair, first_return = _steps(REPAIR_AND_RETURN, instance=1)
    second_repair, second_return = _steps(REPAIR_AND_RETURN, instance=2)

    # The second repair is the latest one when the first telescope returns.
    writer.repair(first, 2, first_repair)
    writer.repair(second, 3, second_repair)
    writer.return_from_repair(first, 4, first_return)
    writer.return_from_repair(second, 5, second_return)

    assert _constraints(writer.log, SYNTHETIC) == _gaps_and(
        5,
        DateConstraint(2, 4, lower=1, upper=10),
        DateConstraint(3, 5, lower=1, upper=10),
    )


def test_a_negative_offset_is_bounded_by_its_linked_entitys_init() -> None:
    # Attached in session 3, three days back: no earlier than session 1's
    # date, when the telescope it is mounted on was installed.
    pack = _cameras_attached_on(-3)
    writer = _Writer(pack)
    scope = writer.install(1)

    writer.attach(scope, 3)

    assert _constraints(writer.log, pack) == _gaps_and(
        3, DateConstraint(1, 3, lower=3)
    )


@pytest.mark.parametrize("day", [0, 2])
def test_a_non_negative_offset_adds_nothing_to_the_gaps(day: int) -> None:
    pack = _cameras_attached_on(day)
    writer = _Writer(pack)
    scope = writer.install(1)

    writer.attach(scope, 3)

    assert _constraints(writer.log, pack) == _gaps_and(3)


def test_a_negative_offset_in_its_linked_entitys_session_cant_be_met() -> None:
    # Attached a day back in the session its telescope was installed in.
    pack = _cameras_attached_on(-1)
    writer = _Writer(pack)
    scope = writer.install(1)

    writer.attach(scope, 1)

    constraints = log_constraints(writer.log, pack)
    assert constraints == [DateConstraint(1, 1, lower=1)]
    assert not feasible(1, constraints)


@pytest.mark.parametrize(
    ("returned_in", "can_be_met"),
    [
        pytest.param(3, True, id="feasible"),
        # Three sessions on are at least three days, past the ETA's two.
        pytest.param(5, False, id="squeezed"),
    ],
)
def test_the_constraints_of_a_log_go_to_the_feasibility_test(
    returned_in: int, can_be_met: bool
) -> None:
    pack = _returning_within((1, 2))

    log = _repaired_and_returned(pack, repaired_in=2, returned_in=returned_in)

    assert feasible(returned_in, log_constraints(log, pack)) is can_be_met


def test_an_eta_step_first_in_its_instance_is_bound_by_nothing() -> None:
    writer = _Writer(SYNTHETIC)
    _, returned = _steps(REPAIR_AND_RETURN)
    scope = writer.install(1)
    writer.repair(scope, 2)

    # Run alone under its intent's name, with no step before it to count from.
    writer.return_from_repair(scope, 3, returned)

    assert _constraints(writer.log, SYNTHETIC) == _gaps_and(3)


def test_a_planned_step_bounds_the_gap_from_the_step_before_it() -> None:
    writer = _Writer(SYNTHETIC)
    writer.install(1)

    planned = PlannedStep(Eta(2, 5), previous=1, session=3)

    assert planned_constraints(writer.log, [planned]) == [
        DateConstraint(1, 3, lower=2, upper=5)
    ]


@pytest.mark.parametrize(
    ("known", "expected"),
    [
        # The lo counts from session 1, which wrote the install day.
        pytest.param(
            True,
            [DateConstraint(1, 4, lower=5), DateConstraint(3, 4, 0, 4)],
            id="referent-known",
        ),
        # Its entity is not made yet, so the hi alone is left.
        pytest.param(False, [DateConstraint(3, 4, 0, 4)], id="no-referent"),
    ],
)
def test_a_planned_from_value_lo_reads_the_referents_day_offset(
    known: bool, expected: list[DateConstraint]
) -> None:
    pack = _refocused_after_repair(5)
    writer = _Writer(pack)
    scope = writer.install(1)
    writer.repair(scope, 3)

    planned = PlannedStep(
        Eta(FromValue(INSTALLED_ON), 4),
        previous=3,
        session=4,
        referent=scope if known else None,
    )

    assert planned_constraints(writer.log, [planned]) == expected


def _refocused_log() -> tuple[Log, LoadedPack]:
    """A repair and a refocus that reads the install day."""

    pack = _refocused_after_repair(5)
    writer = _Writer(pack)
    repair, refocus = _steps(REPAIR_AND_RETURN)
    scope = writer.install(1)
    writer.repair(scope, 3, repair)
    writer.refocus(scope, 4, refocus)

    return writer.log, pack


def _two_repairs_log() -> tuple[Log, LoadedPack]:
    """Two telescopes repaired and returned, their arcs interleaved."""

    writer = _Writer(SYNTHETIC)
    first, second = writer.install(1), writer.install(1)
    first_repair, first_return = _steps(REPAIR_AND_RETURN, instance=1)
    second_repair, second_return = _steps(REPAIR_AND_RETURN, instance=2)
    writer.repair(first, 2, first_repair)
    writer.repair(second, 3, second_repair)
    writer.return_from_repair(first, 4, first_return)
    writer.return_from_repair(second, 5, second_return)

    return writer.log, SYNTHETIC


def _camera_log() -> tuple[Log, LoadedPack]:
    """A camera attached three days back to a telescope installed before."""

    pack = _cameras_attached_on(-3)
    writer = _Writer(pack)
    scope = writer.install(1)
    writer.attach(scope, 3)

    return writer.log, pack


SPLIT_LOGS = pytest.mark.parametrize(
    "written",
    [_refocused_log, _two_repairs_log, _camera_log],
    ids=["from-value", "two-instances", "linked-offset"],
)


@SPLIT_LOGS
def test_bounds_after_added_commands_are_the_whole_logs(
    written: Callable[[], tuple[Log, LoadedPack]],
) -> None:
    log, pack = written()

    for cut in range(len(log.accepted) + 1):
        start = Log().append(log.accepted[:cut])
        later = LogBounds(start, pack).after(log.accepted[cut:])

        assert later.constraints() == log_constraints(log, pack), cut


@SPLIT_LOGS
def test_adding_commands_leaves_the_bounds_they_were_added_to(
    written: Callable[[], tuple[Log, LoadedPack]],
) -> None:
    log, pack = written()

    for cut in range(len(log.accepted) + 1):
        start = Log().append(log.accepted[:cut])
        bounds = LogBounds(start, pack)
        bounds.after(log.accepted[cut:])

        assert bounds.constraints() == log_constraints(start, pack), cut


def test_a_logs_bounds_plan_a_step_as_the_log_does() -> None:
    log, _ = _refocused_log()
    pack = _refocused_after_repair(5)
    (init, *_) = log.accepted[0].records
    assert isinstance(init, InitEvent)
    planned = PlannedStep(
        Eta(FromValue(INSTALLED_ON), 4),
        previous=3,
        session=4,
        referent=init.new_id,
    )

    assert LogBounds(log, pack).planned([planned]) == planned_constraints(
        log, [planned]
    )
