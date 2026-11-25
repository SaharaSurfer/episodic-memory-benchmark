from dataclasses import replace

from hypothesis import given

from mbench.core.legality.predicate import Refusal
from mbench.core.records.log import IntentStep
from mbench.packs.declared import (
    FORCE,
    DisclosureStep,
    EventStep,
    Existing,
    Intent,
)
from mbench.packs.loader import load
from mbench.scenario.intents import StepRefusal
from mbench.scenario.report import ArcOutcome, ArcStepReport
from tests.packs.base.behaviour import (
    ATTACH,
    INSTALL,
    INSTALL_AND_ATTACH,
    INSTALL_STEP,
    LOGBOOK,
    REPAIR_AND_RETURN,
    REPAIR_STEP,
    RETURN_FROM_REPAIR,
    RETURN_STEP,
    SCOPE,
    with_intents,
    with_live_cap,
)
from tests.packs.base.pack import (
    ASTRONOMER,
    CAMERA,
    OBSERVATORY,
    REFOCUS_TELESCOPE,
    TELESCOPE,
)
from tests.scenario.scripted import (
    SEEDS,
    WIDE,
    Due,
    First,
    Wish,
    due_sessions,
    generate_in_band,
    intent_steps,
    uncapped,
)


def _forced_read_out(after: tuple[int, int]) -> DisclosureStep:
    """The logbook must read out the arc's telescope inside the window."""

    return DisclosureStep(
        SCOPE,
        initiator=OBSERVATORY.name,
        source=LOGBOOK,
        after=after,
        then=FORCE,
    )


# Read-out arcs; each read-out says 6 disclosures, as does an install.
SLOW_READ = Intent(
    "slow_read", roles={}, steps=(INSTALL_STEP, _forced_read_out((2, 2)))
)
QUICK_READ = Intent(
    "quick_read", roles={}, steps=(INSTALL_STEP, _forced_read_out((1, 1)))
)
# Started before a `SLOW_READ`, its first read-out runs in between and
# puts it back in line behind that arc; its name sorts after it too. So
# only the intent instance orders its second read-out first.
TWO_READ_OUTS = Intent(
    "two_read_outs",
    roles={},
    steps=(INSTALL_STEP, _forced_read_out((1, 1)), _forced_read_out((1, 1))),
)

# The telescope must come back exactly two sessions on, so its return is
# never offered before it is forced; then the astronomer must refocus it.
REPAIR_AND_RETURN_IN_TWO = Intent(
    "repair_and_return_in_two",
    roles={SCOPE: Existing(TELESCOPE)},
    steps=(
        REPAIR_STEP,
        replace(RETURN_STEP, after=(2, 2)),
        EventStep(
            REFOCUS_TELESCOPE,
            referent=SCOPE,
            initiator=ASTRONOMER.name,
            after=(1, 1),
            then=FORCE,
        ),
    ),
)

PACK = uncapped(
    with_intents(SLOW_READ, QUICK_READ, TWO_READ_OUTS, REPAIR_AND_RETURN_IN_TWO)
)


def _repair_then(*later: Wish) -> list[Wish]:
    """Session 1 installs a telescope, session 2 starts its repair arc."""

    return [INSTALL.name, None, First(REPAIR_AND_RETURN.name), None, *later]


def test_a_force_step_never_picked_runs_first_at_its_windows_last_session() -> (
    None
):
    # The return's window is sessions 3 to 5; session 5 also installs.
    generated = generate_in_band(
        _repair_then(None, None, INSTALL.name, None), PACK, WIDE, 5
    )

    # Offered as due before its last session, and forced, not offered, in it.
    assert due_sessions(generated, REPAIR_AND_RETURN.name) == {3, 4}
    assert intent_steps(generated.base_log) == [
        (1, IntentStep(INSTALL.name, step=0, instance=1)),
        (2, IntentStep(REPAIR_AND_RETURN.name, step=0, instance=2)),
        (5, IntentStep(REPAIR_AND_RETURN.name, step=1, instance=2)),
        (5, IntentStep(INSTALL.name, step=0, instance=3)),
    ]
    assert generated.report.arc_steps == (
        ArcStepReport(
            REPAIR_AND_RETURN.name,
            2,
            step=1,
            outcome=ArcOutcome.FORCED,
            gap=3,
        ),
    )


def test_a_force_step_picked_earlier_in_its_window_is_not_forced_again() -> (
    None
):
    generated = generate_in_band(
        _repair_then(Due(REPAIR_AND_RETURN.name), None, None, None),
        PACK,
        WIDE,
        5,
    )

    assert generated.report.arc_steps == (
        ArcStepReport(
            REPAIR_AND_RETURN.name,
            2,
            step=1,
            outcome=ArcOutcome.CHOSEN,
            gap=1,
        ),
    )


@given(seed=SEEDS)
def test_forced_steps_of_one_session_run_by_intent_instance(seed: int) -> None:
    # Session 1 starts both arcs, 12 disclosures, and so fills the band.
    # Session 2 runs the first read-out, and session 3 the other two.
    generated = generate_in_band(
        [TWO_READ_OUTS.name, SLOW_READ.name, None], PACK, (12, 20), 3, seed
    )

    assert intent_steps(generated.base_log)[-2:] == [
        (3, IntentStep(TWO_READ_OUTS.name, step=2, instance=1)),
        (3, IntentStep(SLOW_READ.name, step=1, instance=2)),
    ]
    assert generated.report.arc_steps == (
        ArcStepReport(
            TWO_READ_OUTS.name, 1, step=1, outcome=ArcOutcome.FORCED, gap=1
        ),
        ArcStepReport(
            TWO_READ_OUTS.name, 1, step=2, outcome=ArcOutcome.FORCED, gap=1
        ),
        ArcStepReport(
            SLOW_READ.name, 2, step=1, outcome=ArcOutcome.FORCED, gap=2
        ),
    )


def test_a_forced_step_that_fills_the_band_ends_the_session() -> None:
    # Each install and read-out says 6, the band's lower edge.
    generated = generate_in_band([QUICK_READ.name], PACK, (6, 9), 2)

    session = generated.report.sessions[1]
    assert (session.length, session.shortfall, session.forced_overshoot) == (
        6,
        0,
        0,
    )
    assert all(offer.session != 2 for offer in generated.offers)


def test_forced_steps_run_past_the_bands_upper_edge_and_end_the_session() -> (
    None
):
    # Each install says 6, which ends its session; session 3 is left to
    # the two forced read-outs alone.
    generated = generate_in_band(
        [SLOW_READ.name, QUICK_READ.name], PACK, (6, 9), 3
    )

    session = generated.report.sessions[2]
    # 12 said, 4 past 8, the most the band [6, 9) holds.
    assert (session.length, session.shortfall, session.forced_overshoot) == (
        12,
        0,
        4,
    )
    assert all(offer.session != 3 for offer in generated.offers)


def test_a_forced_step_whose_gate_fails_is_dropped_and_ends_its_arc() -> None:
    # The repair arc starts in session 2, and in session 3 another intent
    # brings the telescope back before the forced return falls due in 4.
    generated = generate_in_band(
        [
            INSTALL.name,
            None,
            First(REPAIR_AND_RETURN_IN_TWO.name),
            None,
            First(RETURN_FROM_REPAIR.name),
            None,
            None,
            None,
        ],
        PACK,
        WIDE,
        5,
    )

    # Neither the return nor the forced refocus after it ever runs.
    assert intent_steps(generated.base_log) == [
        (1, IntentStep(INSTALL.name, step=0, instance=1)),
        (2, IntentStep(REPAIR_AND_RETURN_IN_TWO.name, step=0, instance=2)),
        (3, IntentStep(RETURN_FROM_REPAIR.name, step=0, instance=3)),
    ]
    assert generated.report.arc_steps == (
        ArcStepReport(
            REPAIR_AND_RETURN_IN_TWO.name,
            2,
            step=1,
            outcome=ArcOutcome.DROPPED,
            gap=2,
            reason=Refusal.GATE_FAILED,
        ),
    )


def test_a_forced_step_the_live_cap_refuses_is_dropped() -> None:
    # One camera at most, and telescopes uncapped. Session 1 mounts a
    # camera on the first telescope, then starts an arc whose camera on
    # the second is forced in session 2, its window's one session.
    install, attach = INSTALL_AND_ATTACH.steps
    assert isinstance(attach, EventStep)
    attach_next_session = replace(
        INSTALL_AND_ATTACH, steps=(install, replace(attach, after=(1, 1)))
    )
    pack = load(
        with_live_cap(
            TELESCOPE,
            None,
            base=with_live_cap(
                CAMERA, (1, 1), base=with_intents(attach_next_session)
            ),
        )
    )
    generated = generate_in_band(
        [
            INSTALL.name,
            First(ATTACH.name),
            INSTALL_AND_ATTACH.name,
            None,
            None,
        ],
        pack,
        WIDE,
        num_sessions=2,
    )

    assert not due_sessions(generated, INSTALL_AND_ATTACH.name)
    assert [session for session, _ in intent_steps(generated.base_log)] == [
        1,
        1,
        1,
    ]
    assert generated.report.arc_steps == (
        ArcStepReport(
            INSTALL_AND_ATTACH.name,
            3,
            step=1,
            outcome=ArcOutcome.DROPPED,
            gap=1,
            reason=StepRefusal.LIVE_CAP,
        ),
    )
