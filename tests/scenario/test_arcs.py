from mbench.core.legality.predicate import Refusal
from mbench.core.legality.replay import replay
from mbench.core.records.commands import MutateCommand, ReadCommand
from mbench.core.records.log import IntentStep, Log
from mbench.packs.declared import (
    DROP,
    DisclosureStep,
    EventStep,
    Existing,
    Intent,
)
from mbench.packs.loader import load
from mbench.scenario.choosers import Candidate, CandidateKind
from mbench.scenario.intents import StepRefusal
from mbench.scenario.report import (
    ArcOutcome,
    ArcStepReport,
    SchedulingReason,
)
from tests.packs.base.behaviour import (
    ATTACH,
    INSTALL,
    INSTALL_AND_ATTACH,
    LOGBOOK,
    REPAIR_AND_RETURN,
    RETURN_FROM_REPAIR,
    SCOPE,
    with_intents,
    with_live_cap,
)
from tests.packs.base.pack import (
    ASTRONOMER,
    CAMERA,
    INSTALL_TELESCOPE,
    OBSERVATORY,
    REFOCUS_TELESCOPE,
    TELESCOPE,
)
from tests.scenario.scripted import (
    Due,
    First,
    Generated,
    Last,
    Wish,
    created,
    generate_in_band,
    uncapped,
)

INSTALL_STEP = EventStep(
    INSTALL_TELESCOPE, creates=SCOPE, initiator=ASTRONOMER.name
)


def _refocus(after: tuple[int, int]) -> EventStep:
    """A refocus of the arc's telescope, an option inside the window."""

    return EventStep(
        REFOCUS_TELESCOPE,
        referent=SCOPE,
        initiator=ASTRONOMER.name,
        after=after,
        then=DROP,
    )


def _read_out(after: tuple[int, int] | None = None) -> DisclosureStep:
    """The logbook reads out all it holds on the arc's telescope."""

    if after is None:
        return DisclosureStep(SCOPE, initiator=OBSERVATORY.name, source=LOGBOOK)

    return DisclosureStep(
        SCOPE,
        initiator=OBSERVATORY.name,
        source=LOGBOOK,
        after=after,
        then=DROP,
    )


# The astronomer may refocus the new telescope two or three sessions on.
REFOCUS_LATER = Intent(
    "refocus_later", roles={}, steps=(INSTALL_STEP, _refocus((2, 3)))
)

# The astronomer may refocus it the next session, and again the one after.
REFOCUS_TWICE = Intent(
    "refocus_twice",
    roles={},
    steps=(INSTALL_STEP, _refocus((1, 1)), _refocus((1, 1))),
)

# The observatory may read out the new telescope a session or two on: a
# due step saying 6, more than a refocus's 1.
READ_LATER = Intent(
    "read_later", roles={}, steps=(INSTALL_STEP, _read_out((1, 2)))
)

# The observatory reads out a telescope, and again the next session. Any
# live telescope can be read out, so only the arc's binding says which one
# the second read-out is of.
READ_TWICE = Intent(
    "read_twice",
    roles={SCOPE: Existing(TELESCOPE)},
    steps=(_read_out(), _read_out((1, 1))),
)

ARC_INTENTS = (REFOCUS_LATER, REFOCUS_TWICE, READ_LATER, READ_TWICE)

# Uncapped, so a low drawn cap can't cut a script short.
PACK = uncapped(with_intents(*ARC_INTENTS))

# Wide enough that a session ends only when the script picks nothing.
WIDE = (50, 100)


def _generate(script: list[Wish], num_sessions: int) -> Generated:
    """Generate on the arcs' pack, every session in the wide band."""

    return generate_in_band(script, PACK, WIDE, num_sessions)


def _due(intent: str, legal: tuple[Candidate, ...]) -> list[Candidate]:
    """The intent's due steps on the list."""

    return [
        candidate
        for candidate in legal
        if (candidate.intent, candidate.kind) == (intent, CandidateKind.DUE)
    ]


def _due_sessions(generated: Generated, intent: str) -> set[int]:
    """The sessions in which the intent's step was offered as due."""

    return {
        offer.session for offer in generated.offers if _due(intent, offer.legal)
    }


def _intent_steps(base_log: Log) -> list[tuple[int, IntentStep | None]]:
    """Per accepted command, its session and intent step."""

    return [
        (accepted.command.session, accepted.intent_step)
        for accepted in base_log.accepted
    ]


def _commands[C](base_log: Log, intent: str, kind: type[C]) -> list[C]:
    """The commands of the kind the intent's steps produced, in log order."""

    return [
        accepted.command
        for accepted in base_log.accepted
        if isinstance(accepted.command, kind)
        and accepted.intent_step is not None
        and accepted.intent_step.intent == intent
    ]


def test_a_due_step_is_offered_from_its_windows_first_session_to_its_last() -> (
    None
):
    # Started in session 1 with a window of two to three sessions, picked
    # in its last; one session-ending wish per session.
    generated = _generate(
        [REFOCUS_LATER.name, None, None, None, Due(REFOCUS_LATER.name), None],
        num_sessions=5,
    )

    assert _due_sessions(generated, REFOCUS_LATER.name) == {3, 4}
    # The chooser is shown the arc's instance and the step's number.
    (due,) = _due(REFOCUS_LATER.name, generated.offers[3].legal)
    assert (due.instance, due.step) == (1, 1)
    # Picked, its command carries them too.
    assert _intent_steps(generated.base_log) == [
        (1, IntentStep(REFOCUS_LATER.name, step=0, instance=1)),
        (4, IntentStep(REFOCUS_LATER.name, step=1, instance=1)),
    ]
    assert generated.report.arc_steps == (
        ArcStepReport(
            REFOCUS_LATER.name, 1, step=1, outcome=ArcOutcome.CHOSEN, gap=3
        ),
    )


def test_a_due_step_acts_on_the_entity_and_instance_its_arc_started() -> None:
    # Another telescope is installed, as a later intent instance, before
    # the refocus falls due; both could be refocused.
    generated = _generate(
        [REFOCUS_LATER.name, None, INSTALL.name, None, Due(REFOCUS_LATER.name)],
        num_sessions=3,
    )

    arcs_telescope, _ = created(generated.base_log, INSTALL_TELESCOPE)
    (refocus,) = _commands(
        generated.base_log, REFOCUS_LATER.name, MutateCommand
    )
    assert refocus.referent == arcs_telescope.new_id
    assert generated.base_log.accepted[-1].intent_step == IntentStep(
        REFOCUS_LATER.name, step=1, instance=1
    )


def test_a_due_step_acts_on_the_entity_its_arc_bound() -> None:
    # Two telescopes, and the arc binds the one last by id, so a step that
    # bound afresh, as the first binding offered, would read out the other.
    generated = _generate(
        [
            INSTALL.name,
            None,
            INSTALL.name,
            Last(READ_TWICE.name),
            None,
            Due(READ_TWICE.name),
            None,
        ],
        num_sessions=3,
    )

    _, bound = sorted(
        init.new_id for init in created(generated.base_log, INSTALL_TELESCOPE)
    )
    reads = _commands(generated.base_log, READ_TWICE.name, ReadCommand)
    assert [(read.session, read.entity) for read in reads] == [
        (2, bound),
        (3, bound),
    ]


def test_a_drop_step_never_picked_is_missed_and_ends_its_arc() -> None:
    generated = _generate([REFOCUS_TWICE.name, None, None, None, None], 4)

    # Offered in its one session only, and its arc's next step never.
    assert _due_sessions(generated, REFOCUS_TWICE.name) == {2}
    assert _intent_steps(generated.base_log) == [
        (1, IntentStep(REFOCUS_TWICE.name, step=0, instance=1))
    ]
    assert generated.report.arc_steps == (
        ArcStepReport(
            REFOCUS_TWICE.name,
            1,
            step=1,
            outcome=ArcOutcome.DROPPED,
            gap=1,
            reason=SchedulingReason.WINDOW_MISSED,
        ),
    )


def test_a_due_step_whose_gate_fails_is_dropped_at_once() -> None:
    # The repair arc starts in session 2, and in session 3, the first of
    # its window, another intent brings the telescope back first.
    generated = _generate(
        [
            INSTALL.name,
            None,
            First(REPAIR_AND_RETURN.name),
            None,
            First(RETURN_FROM_REPAIR.name),
            None,
            None,
            None,
        ],
        num_sessions=5,
    )

    # Offered before the other intent's pick, and never again after it.
    assert _due_sessions(generated, REPAIR_AND_RETURN.name) == {3}
    assert generated.report.arc_steps == (
        ArcStepReport(
            REPAIR_AND_RETURN.name,
            2,
            step=1,
            outcome=ArcOutcome.DROPPED,
            gap=1,
            reason=Refusal.GATE_FAILED,
        ),
    )


def test_a_due_step_the_live_cap_refuses_is_dropped_at_once() -> None:
    # One camera at most, and telescopes uncapped. The arc's camera falls
    # due in session 2, and another intent mounts one on the first
    # telescope first.
    pack = load(
        with_live_cap(
            TELESCOPE,
            None,
            base=with_live_cap(CAMERA, (1, 1), base=with_intents(*ARC_INTENTS)),
        )
    )
    generated = generate_in_band(
        [
            INSTALL.name,
            INSTALL_AND_ATTACH.name,
            None,
            First(ATTACH.name),
            None,
            None,
        ],
        pack,
        WIDE,
        num_sessions=3,
    )

    assert _due_sessions(generated, INSTALL_AND_ATTACH.name) == {2}
    assert generated.report.arc_steps == (
        ArcStepReport(
            INSTALL_AND_ATTACH.name,
            2,
            step=1,
            outcome=ArcOutcome.DROPPED,
            gap=1,
            reason=StepRefusal.LIVE_CAP,
        ),
    )


def test_a_due_step_kept_out_by_the_band_alone_stays_pending() -> None:
    # A read-out says 6. In session 2 a camera's 3 leaves room for only 5
    # below the band's upper edge of 9; session 3 offers it again. Session
    # 1 ends at its install: nothing else fits beside it.
    generated = generate_in_band(
        [
            READ_LATER.name,
            First(ATTACH.name),
            None,
            Due(READ_LATER.name),
        ],
        PACK,
        (7, 9),
        num_sessions=3,
    )

    # Per chooser call: session 2 still offers smaller candidates, such as
    # a repair, after the camera, so its second call shows the read-out
    # left off.
    assert [
        (offer.session, bool(_due(READ_LATER.name, offer.legal)))
        for offer in generated.offers
    ] == [
        (1, False),
        (2, True),
        (2, False),
        (3, True),
        (3, False),
    ]
    assert generated.report.arc_steps == (
        ArcStepReport(
            READ_LATER.name, 1, step=1, outcome=ArcOutcome.CHOSEN, gap=2
        ),
    )


def test_an_arc_whose_window_runs_past_the_last_session_ends_unfinished() -> (
    None
):
    # Its window is sessions 3 to 4, and the scenario ends after 3.
    generated = _generate([REFOCUS_LATER.name, None, None, None], 3)

    assert generated.report.arc_steps == (
        ArcStepReport(
            REFOCUS_LATER.name,
            1,
            step=1,
            outcome=ArcOutcome.DROPPED,
            gap=None,
            reason=SchedulingReason.SCENARIO_ENDED,
        ),
    )
    # The commitment left nothing in the base log: it holds only the step
    # that ran, and replays clean.
    assert _intent_steps(generated.base_log) == [
        (1, IntentStep(REFOCUS_LATER.name, step=0, instance=1))
    ]
    assert replay(generated.base_log, PACK) is None
