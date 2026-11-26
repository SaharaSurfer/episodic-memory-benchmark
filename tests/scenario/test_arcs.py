from mbench.core.legality.replay import replay
from mbench.core.records.commands import MutateCommand, ReadCommand
from mbench.core.records.log import IntentStep, Log
from mbench.packs.declared import (
    DROP,
    DisclosureStep,
    Existing,
    Intent,
    MutateStep,
)
from mbench.scenario.report import (
    ArcOutcome,
    ArcStepReport,
    SchedulingReason,
)
from tests.packs.base.behaviour import (
    ATTACH,
    INSTALL,
    INSTALL_STEP,
    LOGBOOK,
    SCOPE,
    with_intents,
)
from tests.packs.base.pack import (
    ASTRONOMER,
    INSTALL_TELESCOPE,
    OBSERVATORY,
    REFOCUS_TELESCOPE,
    TELESCOPE,
)
from tests.scenario.scripted import (
    WIDE,
    Due,
    First,
    Generated,
    Last,
    Wish,
    created,
    due,
    due_sessions,
    generate_in_band,
    intent_steps,
    uncapped,
)


def _refocus(after: tuple[int, int]) -> MutateStep:
    """A refocus of the arc's telescope, an option inside the window."""

    return MutateStep(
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

# The astronomer may refocus the new telescope the next session, and
# again the one after.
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


def _generate(script: list[Wish], num_sessions: int) -> Generated:
    """Generate on the arcs' pack, every session in the wide band."""

    return generate_in_band(script, PACK, WIDE, num_sessions)


def _commands[C](base_log: Log, intent: str, kind: type[C]) -> list[C]:
    """The commands of the kind the intent's steps produced, in log order."""

    return [
        accepted.command
        for accepted in base_log.accepted
        if isinstance(accepted.command, kind)
        and accepted.intent_step is not None
        and accepted.intent_step.intent == intent
    ]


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
        (offer.session, bool(due(READ_LATER.name, offer.legal)))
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


def test_arcs_never_picked_end_as_missed_or_unfinished() -> None:
    # Both start in session 1 and are never picked again. The second
    # refocus's window is sessions 2 to 2; the later refocus's, 3 to 4, and
    # the scenario ends after 3.
    generated = _generate(
        [REFOCUS_TWICE.name, REFOCUS_LATER.name, None, None, None],
        num_sessions=3,
    )

    # Offered in its window's one session, and its arc's next step never.
    assert due_sessions(generated, REFOCUS_TWICE.name) == {2}
    assert generated.report.arc_steps == (
        ArcStepReport(
            REFOCUS_TWICE.name,
            1,
            step=1,
            outcome=ArcOutcome.DROPPED,
            gap=1,
            reason=SchedulingReason.WINDOW_MISSED,
        ),
        ArcStepReport(
            REFOCUS_LATER.name,
            2,
            step=1,
            outcome=ArcOutcome.DROPPED,
            gap=None,
            reason=SchedulingReason.SCENARIO_ENDED,
        ),
    )
    # The commitments left nothing in the base log: it holds only the
    # steps that ran, and replays clean.
    assert intent_steps(generated.base_log) == [
        (1, IntentStep(REFOCUS_TWICE.name, step=0, instance=1)),
        (1, IntentStep(REFOCUS_LATER.name, step=0, instance=2)),
    ]
    assert replay(generated.base_log, PACK) is None
