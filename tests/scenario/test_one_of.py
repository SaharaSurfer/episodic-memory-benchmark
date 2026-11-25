from dataclasses import replace

from hypothesis import given, settings

from mbench.core.legality.predicate import Refusal
from mbench.core.legality.replay import replay
from mbench.core.records.log import IntentStep
from mbench.packs.declared import (
    FORCE,
    Alt,
    DisclosureStep,
    EventStep,
    Intent,
)
from mbench.packs.loader import load
from mbench.packs.spec import LoadedPack
from mbench.scenario.intents import SkipReason
from mbench.scenario.report import ArcOutcome, ArcStepReport, SkippedStep
from tests.packs.base.behaviour import (
    ATTACH,
    CAMERA_ROLE,
    DECISION_STEP,
    INSTALL,
    LOGBOOK,
    REPAIR_OR_RETIRE,
    REPAIR_STEP,
    RETIRE,
    RETIRE_LIVE,
    RETURN_AND_ATTACH,
    RETURN_FROM_REPAIR,
    one_camera,
    with_intents,
)
from tests.packs.base.pack import (
    ASTRONOMER,
    ATTACH_CAMERA,
    INSTALL_TELESCOPE,
    OBSERVATORY,
)
from tests.scenario.scripted import (
    SEEDS,
    WIDE,
    Due,
    First,
    Generated,
    Wish,
    created,
    due_sessions,
    generate_in_band,
    intent_steps,
    uncapped,
)

PACK = uncapped(with_intents(RETIRE_LIVE))
DECISION = (REPAIR_OR_RETIRE.name, 1)

SPARE = "spare"
# The astronomer installs a spare telescope, which uses no role of the arc.
INSTALL_SPARE = EventStep(
    INSTALL_TELESCOPE, creates=SPARE, initiator=ASTRONOMER.name
)
# The logbook reads out the camera the decision may have mounted.
READ_CAMERA = DisclosureStep(
    CAMERA_ROLE, initiator=OBSERVATORY.name, source=LOGBOOK
)


def _decide_then(name: str, *later: EventStep | DisclosureStep) -> Intent:
    """The decision arc, these steps after its decision."""

    return replace(
        REPAIR_OR_RETIRE, name=name, steps=(REPAIR_STEP, DECISION_STEP, *later)
    )


# The camera read-out and the spare each wait a session of their own.
READ_CAMERA_LATER = _decide_then(
    "read_camera_later",
    replace(READ_CAMERA, after=(1, 1), then=FORCE),
    replace(INSTALL_SPARE, after=(1, 1), then=FORCE),
)
# The camera read-out and the spare run with the decision.
READ_CAMERA_AT_ONCE = _decide_then(
    "read_camera_at_once", READ_CAMERA, INSTALL_SPARE
)


def _keeping(intent: Intent, kept: Alt) -> Intent:
    """The intent with its decision holding only this alternative."""

    repair, _, *later = intent.steps
    decision = replace(DECISION_STEP, alternatives=(kept,))

    return replace(intent, steps=(repair, decision, *later))


def _repair_then(
    *later: Wish, intent: str = REPAIR_OR_RETIRE.name
) -> list[Wish]:
    """Session 1 installs a telescope, session 2 starts its decision arc."""

    return [INSTALL.name, None, First(intent), None, *later]


def _drew_return(generated: Generated) -> bool:
    """Whether the decision drew the return with a camera, not the retiral."""

    return bool(created(generated.base_log, ATTACH_CAMERA))


def _decide(pack: LoadedPack, seed: int) -> Generated:
    """Session 3 picks the decision; session 4 installs another telescope."""

    return generate_in_band(
        _repair_then(Due(REPAIR_OR_RETIRE.name), None, INSTALL.name, None),
        pack,
        WIDE,
        num_sessions=4,
        seed=seed,
    )


def test_alternatives_that_both_pass_are_drawn_by_their_weights() -> None:
    generated = [_decide(PACK, seed) for seed in range(200)]

    # Weighted 4 : 1, so about 160 of 200 draws mount a camera; wide enough
    # to hold the draw's spread, narrow enough to fail 1 : 1 or 1 : 4.
    assert 130 <= sum(map(_drew_return, generated)) <= 185
    # Neither alternative was blocked in any of them.
    assert all(not run.report.blocked_one_ofs for run in generated)


# Any pick fills a session, so each session holds one pick.
ONE_PICK = (1, 50)


GATED_PACK = uncapped(with_intents(READ_CAMERA_LATER, READ_CAMERA_AT_ONCE))


def _gated_out(
    intent: str, num_sessions: int, seed: int = 1, pack: LoadedPack = GATED_PACK
) -> Generated:
    """Session 3 brings the telescope back, so session 4's decision retires."""

    # A session apart: once a session writes the telescope's condition, a
    # second write is refused, which would drop the decision at once.
    return generate_in_band(
        [
            INSTALL.name,
            First(intent),
            First(RETURN_FROM_REPAIR.name),
            Due(intent),
        ],
        pack,
        ONE_PICK,
        num_sessions,
        seed,
    )


def _blocked_by_the_live_cap(seed: int) -> Generated:
    """One camera at most, mounted on the first telescope in session 1."""

    # Either telescope's decision would mount a second camera.
    return generate_in_band(
        [
            INSTALL.name,
            First(ATTACH.name),
            None,
            INSTALL.name,
            None,
            First(REPAIR_OR_RETIRE.name),
            None,
            Due(REPAIR_OR_RETIRE.name),
            None,
        ],
        load(one_camera(with_intents(REPAIR_OR_RETIRE))),
        WIDE,
        num_sessions=4,
        seed=seed,
    )


@given(seed=SEEDS)
@settings(max_examples=25)
def test_with_the_first_alternative_gated_out_the_second_is_drawn(
    seed: int,
) -> None:
    generated = _gated_out(REPAIR_OR_RETIRE.name, 4, seed)

    assert not _drew_return(generated)
    assert intent_steps(generated.base_log)[-1] == (
        4,
        IntentStep(REPAIR_OR_RETIRE.name, step=1, instance=2),
    )
    assert generated.report.arc_steps == (
        ArcStepReport(
            REPAIR_OR_RETIRE.name,
            2,
            step=1,
            outcome=ArcOutcome.CHOSEN,
            gap=2,
        ),
    )
    assert generated.report.blocked_one_ofs == {DECISION: 1}


@given(seed=SEEDS)
@settings(max_examples=25)
def test_with_the_first_alternative_at_the_live_cap_the_second_is_drawn(
    seed: int,
) -> None:
    generated = _blocked_by_the_live_cap(seed)

    # Only the camera of session 1: the decision retired its telescope.
    assert len(created(generated.base_log, ATTACH_CAMERA)) == 1
    assert intent_steps(generated.base_log)[-1] == (
        4,
        IntentStep(REPAIR_OR_RETIRE.name, step=1, instance=4),
    )
    assert generated.report.arc_steps == (
        ArcStepReport(
            REPAIR_OR_RETIRE.name,
            4,
            step=1,
            outcome=ArcOutcome.CHOSEN,
            gap=1,
        ),
    )
    assert generated.report.blocked_one_ofs == {DECISION: 1}


def test_with_every_alternative_refused_the_step_drops_its_arc() -> None:
    # Session 3 retires the telescope while it is away for repair, so it can
    # neither come back nor be retired again.
    generated = generate_in_band(
        _repair_then(
            First(RETIRE_LIVE.name),
            None,
            None,
            None,
            intent=READ_CAMERA_LATER.name,
        ),
        uncapped(with_intents(RETIRE_LIVE, READ_CAMERA_LATER)),
        WIDE,
        num_sessions=5,
    )

    # Offered in session 3 only until the telescope was retired. The spare,
    # on no role of the arc, would be forced in session 4 had the arc gone on.
    assert due_sessions(generated, READ_CAMERA_LATER.name) == {3}
    assert [step for _, step in intent_steps(generated.base_log)] == [
        IntentStep(INSTALL.name, step=0, instance=1),
        IntentStep(READ_CAMERA_LATER.name, step=0, instance=2),
        IntentStep(RETIRE_LIVE.name, step=0, instance=3),
    ]
    assert generated.report.arc_steps == (
        ArcStepReport(
            READ_CAMERA_LATER.name,
            2,
            step=1,
            outcome=ArcOutcome.DROPPED,
            gap=1,
            reason=Refusal.GATE_FAILED,
        ),
    )
    assert generated.report.blocked_one_ofs == {}


def test_a_later_step_on_a_role_the_drawn_alternative_lacks_is_skipped() -> (
    None
):
    generated = _gated_out(READ_CAMERA_LATER.name, 5)

    # The spare is forced in session 5, a session after the decision.
    assert intent_steps(generated.base_log)[-2:] == [
        (4, IntentStep(READ_CAMERA_LATER.name, step=1, instance=2)),
        (5, IntentStep(READ_CAMERA_LATER.name, step=3, instance=2)),
    ]
    assert generated.report.arc_steps == (
        ArcStepReport(
            READ_CAMERA_LATER.name,
            2,
            step=1,
            outcome=ArcOutcome.CHOSEN,
            gap=2,
        ),
        ArcStepReport(
            READ_CAMERA_LATER.name,
            2,
            step=2,
            outcome=ArcOutcome.SKIPPED,
            gap=None,
            reason=SkipReason.ROLE_UNBOUND,
        ),
        ArcStepReport(
            READ_CAMERA_LATER.name,
            2,
            step=3,
            outcome=ArcOutcome.FORCED,
            gap=1,
        ),
    )
    assert generated.report.skipped_steps == (
        SkippedStep(
            READ_CAMERA_LATER.name, 2, step=2, reason=SkipReason.ROLE_UNBOUND
        ),
    )


def test_a_step_in_the_decisions_session_on_an_unmade_role_is_skipped() -> None:
    generated = _gated_out(READ_CAMERA_AT_ONCE.name, 4)

    assert intent_steps(generated.base_log)[-2:] == [
        (4, IntentStep(READ_CAMERA_AT_ONCE.name, step=1, instance=2)),
        (4, IntentStep(READ_CAMERA_AT_ONCE.name, step=3, instance=2)),
    ]
    assert generated.report.skipped_steps == (
        SkippedStep(
            READ_CAMERA_AT_ONCE.name, 2, step=2, reason=SkipReason.ROLE_UNBOUND
        ),
    )


@given(seed=SEEDS)
@settings(max_examples=25)
def test_steps_after_the_draw_fill_alike_whichever_alternative_it_was(
    seed: int,
) -> None:
    spare = _decide_then("spare_at_once", INSTALL_SPARE)
    generated = _gated_out(spare.name, 4, seed, uncapped(with_intents(spare)))
    # Here the retiral is the decision's first alternative, not its second.
    alone = _gated_out(
        spare.name, 4, seed, uncapped(with_intents(_keeping(spare, RETIRE)))
    )

    # The spare after the decision fills from the session's stream, not the
    # drawn alternative's, so its values are the same in both.
    assert generated.base_log == alone.base_log


@given(seed=SEEDS)
@settings(max_examples=25)
def test_the_undrawn_alternatives_dry_run_leaves_no_trace(seed: int) -> None:
    generated = _decide(PACK, seed)
    kept = RETURN_AND_ATTACH if _drew_return(generated) else RETIRE
    alone = _decide(
        uncapped(with_intents(RETIRE_LIVE, _keeping(REPAIR_OR_RETIRE, kept))),
        seed,
    )

    # The ids of session 4's telescope follow on from the drawn
    # alternative's alone, as does every other record. Kept alone, the
    # retiral moves to index 0 and so to another stream; that changes
    # nothing only because retiring fills no values.
    assert generated.base_log == alone.base_log
    assert replay(generated.base_log, PACK) is None
    assert generated.report.arc_steps == alone.report.arc_steps
