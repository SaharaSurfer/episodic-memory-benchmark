from decimal import Decimal

import pytest
from hypothesis import given, settings

from mbench.core.dates import feasible, log_constraints
from mbench.core.values.day_offset import DayOffset
from mbench.core.values.samplers import Choice
from mbench.packs.declared import (
    DROP,
    FORCE,
    Alt,
    DisclosureStep,
    EtaBounds,
    EventStep,
    Intent,
    Pack,
    Rel,
    from_value,
    one_of,
)
from mbench.packs.spec import LoadedPack, Then
from mbench.scenario.choosers import CandidateKind, Uniform
from mbench.scenario.generate import generate
from mbench.scenario.intents import StepRefusal
from mbench.scenario.key import ScenarioKey
from mbench.scenario.report import ArcOutcome, ArcStepReport
from tests.packs.base.behaviour import (
    ATTACH,
    CAMERA_ROLE,
    INSTALL,
    INSTALL_STEP,
    LOGBOOK,
    RETIRE,
    SCOPE,
    with_intents,
)
from tests.packs.base.pack import (
    ASTRONOMER,
    ATTACH_CAMERA,
    BASE_PACK,
    MOUNTED_ON,
    OBSERVATORY,
    REFOCUS_TELESCOPE,
    RETURN_TELESCOPE,
)
from tests.packs.base.samplers import (
    INSTALLED_ON,
    drawing_a_camera_relation,
    drawing_the_install_day,
)
from tests.scenario.scripted import (
    SEEDS,
    UNIFORM_CONFIG,
    UNIFORM_KEYS,
    WIDE,
    Due,
    First,
    Generated,
    due_sessions,
    generate_in_band,
    uncapped,
)

ATTACHED_ON = "attachedOn"


def _install_then_refocus(
    name: str, after: tuple[int, int], then: Then, eta: EtaBounds
) -> Intent:
    """An arc installing a telescope, then refocusing it inside the window."""

    refocus = EventStep(
        REFOCUS_TELESCOPE,
        referent=SCOPE,
        initiator=ASTRONOMER.name,
        after=after,
        then=then,
        eta=eta,
    )

    return Intent(name, roles={}, steps=(INSTALL_STEP, refocus))


# Its refocus is forced the next session, at least five days on.
REFOCUS_LATE = _install_then_refocus("refocus_late", (1, 1), FORCE, (5, None))
# Its refocus is forced the next session, at least five days after the
# install day, drawn as the day the telescope was installed.
REFOCUS_AFTER_INSTALL_DAY = _install_then_refocus(
    "refocus_after_install_day", (1, 1), FORCE, (from_value(INSTALLED_ON), None)
)
# Its refocus is forced the next session, at most three days on: it can't
# share that gap with a refocus reserved five days on.
REFOCUS_SOON = _install_then_refocus("refocus_soon", (1, 1), FORCE, (None, 3))
# Its refocus is forced two sessions on, at most three days on.
REFOCUS_IN_TWO = _install_then_refocus(
    "refocus_in_two", (2, 2), FORCE, (None, 3)
)
# Its refocus may come in any of the next three sessions, four days on at
# the least: never inside a `REFOCUS_IN_TWO` started with it.
REFOCUS_AFTER_FOUR_DAYS = _install_then_refocus(
    "refocus_after_four_days", (1, 3), DROP, (4, None)
)

# Its refocus may come in either of the next two sessions, four days on at
# the least: never inside a `REFOCUS_IN_TWO` started with it.
REFOCUS_SOON_AFTER_FOUR_DAYS = _install_then_refocus(
    "refocus_soon_after_four_days", (1, 2), DROP, (4, None)
)

# Its READ of the new telescope is forced the next session, on or after the
# install day: a READ's ETA reads the entity it states.
READ_AFTER_INSTALL_DAY = Intent(
    "read_after_install_day",
    roles={},
    steps=(
        INSTALL_STEP,
        DisclosureStep(
            SCOPE,
            initiator=OBSERVATORY.name,
            source=LOGBOOK,
            after=(1, 1),
            then=FORCE,
            eta=(from_value(INSTALLED_ON), None),
        ),
    ),
)

# A camera mounted on the telescope the arc installs.
MOUNT_CAMERA = Alt(
    (
        EventStep(
            ATTACH_CAMERA,
            creates=CAMERA_ROLE,
            links={MOUNTED_ON: SCOPE},
            initiator=OBSERVATORY.name,
            source=LOGBOOK,
        ),
    ),
    weight=4,
)
# The next session, at most two days on, the observatory either mounts a
# camera on the new telescope or retires it.
INSTALL_THEN_DECIDE = Intent(
    "install_then_decide",
    roles={},
    steps=(
        INSTALL_STEP,
        one_of((MOUNT_CAMERA, RETIRE), after=(1, 1), then=FORCE, eta=(None, 2)),
    ),
)

# Some session of the next three, four days on at the least, the
# observatory either brings the new telescope back, which it can't, as it
# was never sent away, or retires it. The return comes first, so a
# refusal for dates must win over a refusal for legality before it.
RETURN_OR_RETIRE_AFTER_FOUR_DAYS = Intent(
    "return_or_retire_after_four_days",
    roles={},
    steps=(
        INSTALL_STEP,
        one_of(
            (
                Alt(
                    (
                        EventStep(
                            RETURN_TELESCOPE,
                            referent=SCOPE,
                            initiator=OBSERVATORY.name,
                            source=LOGBOOK,
                        ),
                    )
                ),
                RETIRE,
            ),
            after=(1, 3),
            then=DROP,
            eta=(4, None),
        ),
    ),
)


def _cameras_attached(days_back: int) -> Pack:
    """The synthetic pack, each camera dated this many days back."""

    days = Choice((DayOffset(Decimal(-days_back)),))

    return drawing_a_camera_relation(ATTACHED_ON, Rel(DayOffset), days)


def _pack(*intents: Intent, base: Pack = BASE_PACK) -> LoadedPack:
    """The synthetic behaviour on `base` with these intents, uncapped."""

    return uncapped(with_intents(*intents, base=base))


# A telescope dated five days on, so a refocus from that day is too.
INSTALLED_IN_FIVE_DAYS = drawing_the_install_day(
    Choice((DayOffset(Decimal(5)),))
)
# A camera dated three days back can't go on a telescope installed in its
# session, nor in one at most two days before; one day back, it can.
CAMERAS_THREE_DAYS_BACK = _cameras_attached(3)
CAMERAS_A_DAY_BACK = _cameras_attached(1)


def _starts(generated: Generated, session: int) -> list[set[str]]:
    """Per offer in the session, the intents offered to start."""

    return [
        {
            candidate.intent
            for candidate in offer.legal
            if candidate.kind is CandidateKind.START
        }
        for offer in generated.offers
        if offer.session == session
    ]


def _date_refusals(generated: Generated, intent: str) -> int:
    """The intent's starts the date test refused."""

    return generated.report.refusals.get(
        (intent, StepRefusal.DATE_INFEASIBLE), 0
    )


@pytest.mark.parametrize(
    ("late", "pack"),
    [
        pytest.param(REFOCUS_LATE, _pack(REFOCUS_LATE, REFOCUS_SOON), id="eta"),
        pytest.param(
            REFOCUS_AFTER_INSTALL_DAY,
            _pack(
                REFOCUS_AFTER_INSTALL_DAY,
                REFOCUS_SOON,
                base=INSTALLED_IN_FIVE_DAYS,
            ),
            id="from-value",
        ),
        pytest.param(
            READ_AFTER_INSTALL_DAY,
            _pack(
                READ_AFTER_INSTALL_DAY,
                REFOCUS_SOON,
                base=INSTALLED_IN_FIVE_DAYS,
            ),
            id="read-from-value",
        ),
    ],
)
def test_a_start_squeezing_a_reserved_gap_is_refused_and_counted(
    late: Intent, pack: LoadedPack
) -> None:
    # Session 1 starts the late step, reserved for session 2.
    generated = generate_in_band([late.name, None], pack, WIDE, 2)

    before, after = _starts(generated, session=1)
    assert REFOCUS_SOON.name in before
    assert REFOCUS_SOON.name not in after
    assert _date_refusals(generated, REFOCUS_SOON.name) == 1


def test_a_start_dated_before_its_linked_entitys_session_is_refused() -> None:
    # Session 1 installs a telescope; a camera mounted on it the same
    # session would date three days before it. A session later it fits.
    generated = generate_in_band(
        [INSTALL.name, None, First(ATTACH.name), None],
        _pack(base=CAMERAS_THREE_DAYS_BACK),
        WIDE,
        2,
    )

    assert ATTACH.name not in _starts(generated, session=1)[-1]
    assert _date_refusals(generated, ATTACH.name) == 1


def test_a_one_of_refused_by_legality_and_by_dates_waits_for_its_dates() -> (
    None
):
    # Its return is refused by legality, its retiral by dates: refused for
    # its dates, the step stays pending.
    intent = RETURN_OR_RETIRE_AFTER_FOUR_DAYS

    # Both start in session 1. The forced refocus reserved for session 3
    # holds sessions 2 and 3 within three days of session 1, so the step
    # four days on fits only in session 4.
    generated = generate_in_band(
        [
            REFOCUS_IN_TWO.name,
            intent.name,
            None,
            None,
            None,
            Due(intent.name),
            None,
        ],
        _pack(REFOCUS_IN_TWO, intent),
        WIDE,
        4,
    )

    assert due_sessions(generated, intent.name) == {4}
    assert generated.report.arc_steps == (
        ArcStepReport(
            REFOCUS_IN_TWO.name, 1, step=1, outcome=ArcOutcome.FORCED, gap=2
        ),
        ArcStepReport(intent.name, 2, step=1, outcome=ArcOutcome.CHOSEN, gap=3),
    )


def test_a_drop_step_dated_out_of_its_whole_window_is_dropped_for_dates() -> (
    None
):
    intent = REFOCUS_SOON_AFTER_FOUR_DAYS

    # Both start in session 1. The forced refocus reserved for session 3
    # holds sessions 2 and 3 within three days of session 1, the step's
    # whole window.
    generated = generate_in_band(
        [REFOCUS_IN_TWO.name, intent.name, None, None, None],
        _pack(REFOCUS_IN_TWO, intent),
        WIDE,
        3,
    )

    assert not due_sessions(generated, intent.name)
    assert generated.report.arc_steps == (
        ArcStepReport(
            REFOCUS_IN_TWO.name, 1, step=1, outcome=ArcOutcome.FORCED, gap=2
        ),
        ArcStepReport(
            intent.name,
            2,
            step=1,
            outcome=ArcOutcome.DROPPED,
            gap=2,
            reason=StepRefusal.DATE_INFEASIBLE,
        ),
    )


@pytest.mark.parametrize(
    ("pack", "blocked"),
    [
        pytest.param(
            _pack(INSTALL_THEN_DECIDE, base=CAMERAS_THREE_DAYS_BACK),
            {(INSTALL_THEN_DECIDE.name, 1): 1},
            id="camera-too-early",
        ),
        pytest.param(
            _pack(INSTALL_THEN_DECIDE, base=CAMERAS_A_DAY_BACK),
            {},
            id="camera-fits",
        ),
    ],
)
@given(seed=SEEDS)
@settings(max_examples=20)
def test_a_one_of_alternative_failing_only_the_date_test_is_never_drawn(
    pack: LoadedPack, blocked: dict[tuple[str, int], int], seed: int
) -> None:
    # Session 1 starts the arc; session 2 forces the decision, at most two
    # days on. The retiral has no date to fail.
    generated = generate_in_band(
        [INSTALL_THEN_DECIDE.name, None], pack, WIDE, 2, seed
    )

    assert generated.report.blocked_one_ofs == blocked
    assert generated.report.arc_steps == (
        ArcStepReport(
            INSTALL_THEN_DECIDE.name,
            1,
            step=1,
            outcome=ArcOutcome.FORCED,
            gap=1,
        ),
    )
    # A camera drawn though it fails would leave dates no calendar meets.
    assert feasible(2, log_constraints(generated.base_log, pack))


def _then(step: ArcStepReport) -> Then:
    """Whether the arc step was an obligation or an option."""

    window = UNIFORM_PACK.intents[step.intent].steps[step.step].window
    assert window is not None
    return window.then


UNIFORM_PACK = _pack(
    REFOCUS_LATE,
    REFOCUS_SOON,
    REFOCUS_IN_TWO,
    REFOCUS_AFTER_FOUR_DAYS,
    INSTALL_THEN_DECIDE,
    RETURN_OR_RETIRE_AFTER_FOUR_DAYS,
    base=CAMERAS_THREE_DAYS_BACK,
)


@given(key=UNIFORM_KEYS)
@settings(max_examples=30)
def test_under_uniform_no_forced_step_is_dropped_for_its_dates(
    key: ScenarioKey,
) -> None:
    base_log, _, report = generate(key, UNIFORM_PACK, UNIFORM_CONFIG, Uniform())

    # A `DROP` step its dates keep out to its window's end is dropped for
    # them; a forced one never is.
    assert not any(
        step.outcome is ArcOutcome.DROPPED
        and step.reason == StepRefusal.DATE_INFEASIBLE
        and _then(step) is Then.FORCE
        for step in report.arc_steps
    )
    assert feasible(
        len(base_log.sessions), log_constraints(base_log, UNIFORM_PACK)
    )
