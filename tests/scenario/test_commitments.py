from collections.abc import Mapping
from typing import cast

import pytest

from mbench.core.dates import PlannedStep
from mbench.core.legality.predicate import Refusal
from mbench.core.log_builder import DryRun
from mbench.core.records.ids import NodeId
from mbench.packs.spec import (
    Eta,
    LoadedDisclosureStep,
    LoadedInitStep,
    LoadedIntent,
    LoadedIntentStep,
    LoadedMutateStep,
    Then,
    Window,
)
from mbench.scenario.commitments import Commitments
from mbench.scenario.dry_runs import (
    GroupRefusal,
    GroupRun,
    SkipReason,
    StepRefusal,
)
from mbench.scenario.report import (
    ArcOutcome,
    ArcStepReport,
    SchedulingReason,
    SkippedStep,
)

SCOPE = "scope"
CAMERA = "camera"
ASTRONOMER = "astronomer"

# The telescope an arc installed, and another for a later step group.
TELESCOPE = NodeId("telescope")
OTHER_TELESCOPE = NodeId("other_telescope")
INSTALLED = {SCOPE: TELESCOPE}

# Commitments read no ActionType, so any name serves.
INSTALL = LoadedInitStep("install", ASTRONOMER, creates=SCOPE)


def _refocus(
    after: tuple[int, int], then: Then, eta: Eta | None = None
) -> LoadedMutateStep:
    """A refocus of the arc's telescope, windowed as given."""

    low, high = after

    return LoadedMutateStep(
        "refocus",
        ASTRONOMER,
        referent=SCOPE,
        window=Window(low, high, then),
        eta=eta,
    )


def _read(
    role: str, after: tuple[int, int], eta: Eta | None = None
) -> LoadedDisclosureStep:
    """A forced read-out of the arc's entity in the role."""

    low, high = after

    return LoadedDisclosureStep(
        role,
        ASTRONOMER,
        "logbook",
        window=Window(low, high, Then.FORCE),
        eta=eta,
    )


def _read_now(role: str) -> LoadedDisclosureStep:
    """A read-out of the arc's entity in the role, with the step before."""

    return LoadedDisclosureStep(role, ASTRONOMER, "logbook")


def _run(
    entities: Mapping[str, NodeId], skipped: tuple[int, ...] = ()
) -> GroupRun:
    """A passing run leaving these entities and skipped steps."""

    # Commitments read a run's entities and skipped steps, never its log.
    return GroupRun(cast(DryRun, None), entities, skipped)


def _arc(name: str, *later: LoadedIntentStep) -> LoadedIntent:
    """An arc installing a telescope, then running these steps."""

    return LoadedIntent(name, roles={}, steps=(INSTALL, *later))


def _start(
    commitments: Commitments, intent: LoadedIntent, session: int = 1
) -> int:
    """Start the arc on the telescope it installs; its instance."""

    return commitments.start(intent, (), _run(INSTALLED), session)


def _due(commitments: Commitments, session: int) -> list[tuple[int, int]]:
    """The (instance, step) of each step due in the session."""

    return [(c.instance, c.step) for c in commitments.due(session)]


def _forced(commitments: Commitments, session: int) -> list[tuple[int, int]]:
    """The (instance, step) of each step forced in the session, in order."""

    return [(c.instance, c.step) for c in commitments.forced(session)]


REFOCUS_LATER = _arc("refocus_later", _refocus((2, 3), Then.DROP))
REFOCUS_NEXT = _arc("refocus_next", _refocus((1, 1), Then.DROP))
MUST_REFOCUS = _arc("must_refocus", _refocus((1, 2), Then.FORCE))


def test_a_step_is_due_from_its_windows_first_session_to_its_last() -> None:
    commitments = Commitments(num_sessions=5)
    instance = _start(commitments, REFOCUS_LATER)

    assert {
        session
        for session in range(1, 6)
        if _due(commitments, session) == [(instance, 1)]
    } == {3, 4}


def test_a_drop_step_never_advanced_is_missed_at_its_windows_end() -> None:
    commitments = Commitments(num_sessions=4)
    _start(commitments, REFOCUS_NEXT)

    commitments.end_session(1)
    assert not commitments.arc_steps

    # Its window's last session runs only what was picked.
    assert not _forced(commitments, 2)
    commitments.end_session(2)
    assert commitments.arc_steps == (
        ArcStepReport(
            REFOCUS_NEXT.name,
            1,
            step=1,
            outcome=ArcOutcome.DROPPED,
            gap=1,
            reason=SchedulingReason.WINDOW_MISSED,
        ),
    )
    assert not _due(commitments, 2)


@pytest.mark.parametrize(
    "reason",
    [
        pytest.param(Refusal.GATE_FAILED, id="gate"),
        pytest.param(StepRefusal.LIVE_CAP, id="live-cap"),
    ],
)
def test_a_due_step_refused_but_for_its_dates_is_dropped_at_once(
    reason: GroupRefusal,
) -> None:
    commitments = Commitments(num_sessions=5)
    instance = _start(commitments, REFOCUS_LATER)

    commitments.refused(instance, reason, session=3)

    assert not _due(commitments, 3)
    assert commitments.arc_steps == (
        ArcStepReport(
            REFOCUS_LATER.name,
            instance,
            step=1,
            outcome=ArcOutcome.DROPPED,
            gap=2,
            reason=reason,
        ),
    )


def test_a_due_step_refused_for_its_dates_stays_pending() -> None:
    commitments = Commitments(num_sessions=5)
    instance = _start(commitments, REFOCUS_LATER)

    commitments.refused(instance, StepRefusal.DATE_INFEASIBLE, session=3)
    commitments.end_session(3)

    assert _due(commitments, 4) == [(instance, 1)]
    assert not commitments.arc_steps


def test_a_drop_step_last_refused_for_its_dates_is_dropped_for_them() -> None:
    commitments = Commitments(num_sessions=4)
    instance = _start(commitments, REFOCUS_NEXT)

    commitments.refused(instance, StepRefusal.DATE_INFEASIBLE, session=2)
    assert not commitments.arc_steps

    commitments.end_session(2)
    assert commitments.arc_steps == (
        ArcStepReport(
            REFOCUS_NEXT.name,
            instance,
            step=1,
            outcome=ArcOutcome.DROPPED,
            gap=1,
            reason=StepRefusal.DATE_INFEASIBLE,
        ),
    )


@pytest.mark.parametrize(
    ("refused_in", "passed"),
    [
        # Refused for its dates, then fit later in the session: the
        # chooser could have picked it.
        pytest.param(3, True, id="passed-after"),
        # Refused for its dates a session before its last, never tried in
        # the last.
        pytest.param(2, False, id="earlier-session"),
    ],
)
def test_a_drop_step_not_last_refused_for_its_dates_is_missed(
    refused_in: int, passed: bool
) -> None:
    commitments = Commitments(num_sessions=5)
    instance = _start(
        commitments, _arc("refocus_soon", _refocus((1, 2), Then.DROP))
    )

    commitments.refused(instance, StepRefusal.DATE_INFEASIBLE, refused_in)
    if passed:
        commitments.passed(instance)
    commitments.end_session(2)
    commitments.end_session(3)

    assert [step.reason for step in commitments.arc_steps] == [
        SchedulingReason.WINDOW_MISSED
    ]


def test_a_step_whose_window_runs_past_the_last_session_ends_unfinished() -> (
    None
):
    # Its window is sessions 3 to 4, and the scenario ends after 3.
    commitments = Commitments(num_sessions=3)
    _start(commitments, REFOCUS_LATER)

    for session in range(1, 4):
        commitments.end_session(session)
    commitments.end_scenario()

    assert commitments.arc_steps == (
        ArcStepReport(
            REFOCUS_LATER.name,
            1,
            step=1,
            outcome=ArcOutcome.DROPPED,
            gap=None,
            reason=SchedulingReason.SCENARIO_ENDED,
        ),
    )


def test_forced_steps_of_one_session_come_by_intent_instance() -> None:
    # Both start in session 1. The first arc's first refocus runs in
    # session 2 and puts it back in line behind the second arc; its name
    # sorts after it too. So only the intent instance orders it first.
    two_refocuses = _arc(
        "two_refocuses",
        _refocus((1, 1), Then.FORCE),
        _refocus((1, 1), Then.FORCE),
    )
    refocus_in_two = _arc("refocus_in_two", _refocus((2, 2), Then.FORCE))
    commitments = Commitments(num_sessions=3)
    first = _start(commitments, two_refocuses)
    second = _start(commitments, refocus_in_two)

    assert _forced(commitments, 2) == [(first, 1)]
    commitments.advance(first, _run(INSTALLED), session=2, forced=True)

    assert _forced(commitments, 3) == [(first, 2), (second, 1)]
    assert commitments.arc_steps == (
        ArcStepReport(
            two_refocuses.name, first, step=1, outcome=ArcOutcome.FORCED, gap=1
        ),
    )


def test_a_force_step_advanced_earlier_in_its_window_is_not_forced() -> None:
    # Its first refocus may come a session or two on, and must by then;
    # the second must come the session after the first.
    intent = _arc(
        "refocus_soon_then_again",
        _refocus((1, 2), Then.FORCE),
        _refocus((1, 1), Then.FORCE),
    )
    commitments = Commitments(num_sessions=3)
    instance = _start(commitments, intent)

    assert not _forced(commitments, 2)
    commitments.advance(instance, _run(INSTALLED), session=2)

    # Session 3 forces the second refocus, not the first again.
    assert _forced(commitments, 3) == [(instance, 2)]
    assert commitments.arc_steps == (
        ArcStepReport(
            intent.name, instance, step=1, outcome=ArcOutcome.CHOSEN, gap=1
        ),
    )


@pytest.mark.parametrize(
    "reason",
    [
        # Never refused for its dates there, but dropped if it were.
        pytest.param(StepRefusal.DATE_INFEASIBLE, id="dates"),
        pytest.param(Refusal.GATE_FAILED, id="gate"),
    ],
)
def test_a_forced_step_refused_is_dropped_for_any_reason(
    reason: GroupRefusal,
) -> None:
    commitments = Commitments(num_sessions=3)
    instance = _start(commitments, MUST_REFOCUS)

    commitments.refused(instance, reason, session=3)

    assert not _forced(commitments, 3)
    assert commitments.arc_steps == (
        ArcStepReport(
            MUST_REFOCUS.name,
            instance,
            step=1,
            outcome=ArcOutcome.DROPPED,
            gap=2,
            reason=reason,
        ),
    )


def test_intent_instances_keep_counting_across_sessions() -> None:
    # A one-session errand is numbered too, though it leaves no step pending.
    errand = LoadedIntent("install", roles={}, steps=(INSTALL,))
    commitments = Commitments(num_sessions=3)

    assert commitments.next_instance == 1
    instances = [_start(commitments, errand, session) for session in (1, 2, 3)]

    assert instances == [1, 2, 3]
    assert commitments.next_instance == 4
    assert not any(_due(commitments, session) for session in (1, 2, 3))


def test_unbound_groups_are_skipped_and_the_next_window_counts_on() -> None:
    # No camera was ever mounted, so both read-outs are skipped as the arc
    # starts, and the refocus waits two sessions from the install's.
    intent = _arc(
        "read_cameras_then_refocus",
        _read(CAMERA, (1, 1)),
        _read(CAMERA, (1, 1)),
        _refocus((2, 2), Then.DROP),
    )
    commitments = Commitments(num_sessions=5)
    instance = _start(commitments, intent)

    assert commitments.arc_steps == tuple(
        ArcStepReport(
            intent.name,
            instance,
            step=step,
            outcome=ArcOutcome.SKIPPED,
            gap=None,
            reason=SkipReason.ROLE_UNBOUND,
        )
        for step in (1, 2)
    )
    assert commitments.skipped_steps == tuple(
        SkippedStep(intent.name, instance, step, SkipReason.ROLE_UNBOUND)
        for step in (1, 2)
    )
    assert not _forced(commitments, 2)
    assert _due(commitments, 3) == [(instance, 3)]


def test_a_role_made_by_an_advanced_step_binds_the_steps_after_it() -> None:
    # The arc mounts a camera along the way, then must read it out.
    intent = _arc(
        "mount_then_read", _refocus((1, 1), Then.DROP), _read(CAMERA, (1, 1))
    )
    commitments = Commitments(num_sessions=3)
    instance = _start(commitments, intent)

    commitments.advance(
        instance, _run({**INSTALLED, CAMERA: NodeId("camera")}), session=2
    )

    assert _forced(commitments, 3) == [(instance, 2)]
    assert [step.outcome for step in commitments.arc_steps] == [
        ArcOutcome.CHOSEN
    ]


def test_a_group_on_a_role_an_advanced_step_never_made_is_skipped() -> None:
    # The arc may mount a camera along the way; this time it did not.
    intent = _arc(
        "maybe_mount_then_read",
        _refocus((1, 1), Then.DROP),
        _read(CAMERA, (1, 1)),
        _refocus((1, 1), Then.DROP),
    )
    commitments = Commitments(num_sessions=4)
    instance = _start(commitments, intent)

    commitments.advance(instance, _run(INSTALLED), session=2)

    assert commitments.skipped_steps == (
        SkippedStep(intent.name, instance, 2, SkipReason.ROLE_UNBOUND),
    )
    assert not _forced(commitments, 3)
    assert _due(commitments, 3) == [(instance, 3)]


def test_skipped_steps_of_runs_and_whole_groups_come_by_instance() -> None:
    # No camera is ever mounted. The first arc's refocus runs, and the
    # read-out beside it is skipped; the second arc's read-out at its
    # install is skipped, then its later group whole.
    refocus_and_read = _arc(
        "refocus_and_read", _refocus((1, 1), Then.DROP), _read_now(CAMERA)
    )
    read_at_install = LoadedIntent(
        "read_at_install",
        roles={},
        steps=(INSTALL, _read_now(CAMERA), _read(CAMERA, (1, 1))),
    )
    commitments = Commitments(num_sessions=3)
    first = _start(commitments, refocus_and_read)
    # Recorded before the first arc's, which comes when it advances.
    second = commitments.start(
        read_at_install, (), _run(INSTALLED, skipped=(1,)), session=1
    )

    commitments.advance(first, _run(INSTALLED, skipped=(2,)), session=2)

    assert commitments.skipped_steps == (
        SkippedStep(refocus_and_read.name, first, 2, SkipReason.ROLE_UNBOUND),
        SkippedStep(read_at_install.name, second, 1, SkipReason.ROLE_UNBOUND),
        SkippedStep(read_at_install.name, second, 2, SkipReason.ROLE_UNBOUND),
    )


# Forced a session or two on, at least five days later; then forced two
# sessions on with no ETA; then a read-out forced the session after,
# within three days. The option after them, and what follows it, are
# never reserved.
TAIL = _arc(
    "tail",
    _refocus((1, 2), Then.FORCE, Eta(5, None)),
    _refocus((2, 2), Then.FORCE),
    _read(SCOPE, (1, 1), Eta(None, 3)),
    _refocus((1, 1), Then.DROP, Eta(1, None)),
    _refocus((1, 1), Then.FORCE, Eta(1, None)),
)
UNWINDOWED = LoadedIntent("unwindowed", roles={}, steps=(INSTALL,))


def test_a_reservation_places_each_forced_step_at_its_windows_last() -> None:
    commitments = Commitments(num_sessions=10)
    _start(commitments, TAIL)

    # A start with no tail of its own reserves the pending arc's alone.
    assert commitments.reservation(
        UNWINDOWED, 0, 1, INSTALLED, continues=None
    ) == [
        PlannedStep(Eta(5, None), previous=1, session=3, referent=TELESCOPE),
        PlannedStep(Eta(None, 3), previous=5, session=6, referent=TELESCOPE),
    ]


def test_a_step_reserved_past_the_last_session_adds_no_constraint() -> None:
    # The first forced step lands in the last session; the rest would
    # land past it.
    commitments = Commitments(num_sessions=3)
    _start(commitments, TAIL)

    assert commitments.reservation(
        UNWINDOWED, 0, 1, INSTALLED, continues=None
    ) == [PlannedStep(Eta(5, None), previous=1, session=3, referent=TELESCOPE)]


def test_a_reservation_holds_the_tail_a_run_leaves_not_the_one_it_ends() -> (
    None
):
    commitments = Commitments(num_sessions=10)
    instance = _start(commitments, TAIL)
    moved = {SCOPE: OTHER_TELESCOPE}

    # The arc's first forced step run early, in session 2, on another
    # telescope: its tail now counts from there.
    assert commitments.reservation(TAIL, 1, 2, moved, continues=instance) == [
        PlannedStep(
            Eta(None, 3), previous=4, session=5, referent=OTHER_TELESCOPE
        )
    ]
    # Another start of the arc in session 2 leaves both tails.
    assert commitments.reservation(TAIL, 0, 2, moved, continues=None) == [
        PlannedStep(Eta(5, None), previous=1, session=3, referent=TELESCOPE),
        PlannedStep(Eta(None, 3), previous=5, session=6, referent=TELESCOPE),
        PlannedStep(
            Eta(5, None), previous=2, session=4, referent=OTHER_TELESCOPE
        ),
        PlannedStep(
            Eta(None, 3), previous=6, session=7, referent=OTHER_TELESCOPE
        ),
    ]
