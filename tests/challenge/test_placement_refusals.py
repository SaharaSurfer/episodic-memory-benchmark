from collections import Counter
from dataclasses import replace

from mbench.challenge.construction import (
    Challenge,
    NoCandidateLeft,
    PlacementRefusal,
    construct_challenge,
)
from mbench.core.records.ids import NodeId
from mbench.core.records.log import IntentStep
from mbench.core.regeneration_log import Level, Outcome, Retry, Stage
from mbench.packs.declared import DROP, FORCE, Existing, Intent, MutateStep
from tests.challenge.building import (
    NO_RESTARTS,
    SEEDS,
    TWO_VERSIONS,
    assert_even_shares,
    built,
    given_up,
    read_out_of_its_window,
    retries_at,
    three_versions_on_one,
    top_up_points,
    two_versions_over_seeds,
    window_points,
)
from tests.challenge.writer import (
    CONDITION_UNASKED,
    PACK,
    Writer,
    condition_unasked,
    one_version_backbone,
    plain_intents,
)
from tests.packs.base.behaviour import (
    INSTALL_AND_REFOCUS,
    INSTALL_STEP,
    SCOPE,
)
from tests.packs.base.pack import (
    ASTRONOMER,
    REFOCUS_TELESCOPE,
    REPAIR_TELESCOPE,
    TELESCOPE,
)
from tests.packs.base.values import EAST, HIGH, LOW, REFLEX, SOUTH

# A telescope is sent for repair exactly two sessions and two days after it
# is installed, so the session between is a day after the install.
INSTALL_THEN_REPAIR = Intent(
    "install_then_repair",
    roles={},
    steps=(
        INSTALL_STEP,
        MutateStep(
            REPAIR_TELESCOPE,
            referent=SCOPE,
            initiator=ASTRONOMER.name,
            after=(2, 2),
            then=FORCE,
            eta=(2, 2),
        ),
    ),
)


# A new telescope is refocused no sooner than twenty days after its install,
# far above the idle range's gaps.
LATE_REFOCUS = replace(
    INSTALL_AND_REFOCUS,
    steps=(
        INSTALL_STEP,
        replace(INSTALL_AND_REFOCUS.steps[1], eta=(20, None)),
    ),
)


# A telescope in use is refocused on its own, at any time.
REFOCUS_ALONE = Intent(
    "refocus_telescope",
    roles={SCOPE: Existing(TELESCOPE)},
    steps=(
        MutateStep(
            REFOCUS_TELESCOPE, referent=SCOPE, initiator=ASTRONOMER.name
        ),
    ),
)

# A new telescope refocused nine sessions after its install, past the end
# of any base here.
REFOCUSED_LONG_AFTER_INSTALL = Intent(
    "refocused_long_after_install",
    roles={},
    steps=(
        INSTALL_STEP,
        MutateStep(
            REFOCUS_TELESCOPE,
            referent=SCOPE,
            initiator=ASTRONOMER.name,
            after=(9, 9),
            then=DROP,
        ),
    ),
)

# Enough draws that a share of a half, three standard deviations wide,
# leaves out the quarter a session drawn first would give.
SHARE_SEEDS = 200


def _filled(writer: Writer, scope: NodeId) -> None:
    """Give each of sessions 2 to 5 a record writing nothing on scope."""

    # Two cameras mounted on it, then two telescopes with no magnification,
    # which no top-up may move: the pack names no more models and mounts.
    writer.attach(scope, 2)
    writer.attach(scope, 3, model=REFLEX)
    writer.install(4, SOUTH, magnification=None)
    writer.install(5, EAST, magnification=None)


def _three_versions_on_one() -> list[Challenge | NoCandidateLeft]:
    """The outcomes of topping the one-version backbone up to three."""

    return [three_versions_on_one(NO_RESTARTS, seed) for seed in range(SEEDS)]


def _sessions(challenges: list[Challenge]) -> set[int]:
    """The sessions the challenges' top-ups took."""

    return {point.session for point in top_up_points(challenges)}


def _reasons(challenges: list[Challenge]) -> set[PlacementRefusal]:
    """Every reason a placement of the challenges was refused for."""

    return {
        reason
        for challenge in challenges
        for reason in challenge.report.placement_refusals
    }


def test_a_top_up_lands_only_in_its_mirrored_steps_window() -> None:
    writer = Writer()
    scope = writer.install(1)
    # No later session writes on it.
    _filled(writer, scope)

    challenges = two_versions_over_seeds(writer.log)

    # Only a step refocusing a new telescope a session or two after its
    # install refocuses one, so sessions 4 and 5 are never taken.
    assert _sessions(challenges) == {2, 3}


def test_a_top_ups_window_counts_from_its_entitys_latest_earlier_write() -> (
    None
):
    writer = Writer()
    scope = writer.install(1)
    writer.attach(scope, 2)
    writer.attach(scope, 3, model=REFLEX)
    # The latest writes on the telescope before sessions 5 to 7.
    writer.repair(scope, 4)
    writer.bring_back(scope, 5)
    writer.install(6, SOUTH, magnification=None)
    writer.install(7, EAST, magnification=None)

    taken = _sessions(two_versions_over_seeds(writer.log))

    # Session 4 counts from the install, past the window; 5 from the
    # repair, and 6 and 7 from the return, the latest, a session or two
    # before. Counted from the repair, 7 would be past it too.
    assert taken == {2, 3, 5, 6, 7}


def test_a_top_ups_mirrored_step_is_drawn_before_its_session() -> None:
    pack = condition_unasked(
        plain_intents(REFOCUS_ALONE, REFOCUSED_LONG_AFTER_INSTALL)
    )
    writer = Writer(pack)
    scope = writer.install(1)
    _filled(writer, scope)

    mirrored: Counter[str] = Counter()
    dropped = 0
    for task_seed in range(SHARE_SEEDS):
        challenge = built(
            writer.log, TWO_VERSIONS, pack=pack, task_seed=task_seed
        )
        (top_up,) = challenge.injection_log
        assert top_up.accepted.intent_step is not None
        mirrored[top_up.accepted.intent_step.intent] += 1
        dropped += challenge.report.placement_refusals.get(
            PlacementRefusal.NO_LEGAL_SESSION, 0
        )

    # A refocus on its own may land in any of sessions 2 to 5, one after an
    # install only in 2 or 3, and one nine sessions after it in none: so
    # the first two are drawn alike, though the second allows fewer
    # sessions, and the third, drawn, is dropped.
    assert_even_shares(mirrored, {REFOCUS_ALONE.name, INSTALL_AND_REFOCUS.name})
    assert dropped > 0


def test_a_step_refused_at_every_point_it_allows_is_drawn_again() -> None:
    pack = condition_unasked(plain_intents(REFOCUS_ALONE))
    writer = Writer(pack)
    read_out_of_its_window(writer)
    writer.install(5, SOUTH, magnification=None)

    mirrored: Counter[str] = Counter()
    for task_seed in range(SEEDS):
        challenge = built(
            writer.log, TWO_VERSIONS, pack=pack, task_seed=task_seed
        )
        (top_up,) = challenge.injection_log
        assert top_up.accepted.intent_step is not None
        mirrored[top_up.accepted.intent_step.intent] += 1
        assert top_up.point.session >= 4

    # The READ refuses each point of sessions 2 and 3, all a refocus after
    # an install allows, so that step, drawn, gives way to the refocus on
    # its own, which may follow the READ.
    assert mirrored == {REFOCUS_ALONE.name: SEEDS}


def test_a_top_up_with_no_session_left_fails_with_no_legal_session() -> None:
    failed = [
        outcome
        for outcome in _three_versions_on_one()
        if isinstance(outcome, NoCandidateLeft)
    ]

    # A first top-up in session 3, the base's last, leaves the second none.
    assert failed
    for outcome in failed:
        assert outcome.report.placement_refusals == {
            PlacementRefusal.NO_LEGAL_SESSION: 1
        }
        # No try was refused, so no session was retried: the target is
        # given up, its one record.
        assert outcome.report.retries == (given_up(Outcome.FAILED),)


def test_a_later_top_up_is_never_offered_an_earlier_ones_session() -> None:
    challenges = [
        outcome
        for outcome in _three_versions_on_one()
        if isinstance(outcome, Challenge)
    ]

    # A first top-up in session 2 leaves the second session 3: offered
    # session 2 again, it would be refused there before taking 3.
    assert challenges
    for challenge in challenges:
        assert [
            injection.point.session for injection in challenge.injection_log
        ] == [2, 3]
        assert challenge.report.placement_refusals == {}
        assert challenge.report.retries == ()


def test_a_point_the_predicate_refuses_is_logged_by_its_reason() -> None:
    writer = Writer()
    scope = writer.install(1)
    writer.attach(scope, 2)
    # Live at the start of session 3, retired after its one step group.
    writer.retire(scope, 3)

    challenges = two_versions_over_seeds(writer.log)

    assert _reasons(challenges) == {PlacementRefusal.PREDICATE}


def test_a_point_the_downstream_replay_refuses_is_one_session_level_retry() -> (
    None
):
    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    # Three values of its magnification leave the telescope's condition the
    # one pair a two-version cell may top up.
    writer.refocus(scope, 2, HIGH)
    writer.refocus(scope, 3, LOW)
    # A camera goes only on a telescope in use: a move of its condition
    # before this makes the attach illegal.
    writer.attach(scope, 4)

    retried = 0
    for challenge in two_versions_over_seeds(writer.log, PACK):
        report = challenge.report
        assert set(report.placement_refusals) <= {
            PlacementRefusal.DOWNSTREAM_REPLAY
        }
        refusals = report.placement_refusals.get(
            PlacementRefusal.DOWNSTREAM_REPLAY, 0
        )

        # Each retry fails into the next refusal, but the last, which
        # finds the point that is kept.
        assert report.retries == tuple(
            Retry(
                Stage.CHALLENGE_CONSTRUCTION,
                Level.SESSION,
                PlacementRefusal.DOWNSTREAM_REPLAY,
                Outcome.SUCCEEDED if index == refusals - 1 else Outcome.FAILED,
                changes_content=True,
            )
            for index in range(refusals)
        )
        retried += refusals

    assert retried


def test_a_point_leaving_no_dating_is_logged_and_never_taken() -> None:
    pack = condition_unasked(plain_intents(INSTALL_THEN_REPAIR))
    writer = Writer(pack)
    arc = INSTALL_THEN_REPAIR.name
    scope = writer.install(1, step=IntentStep(arc, 0, 1))
    writer.attach(scope, 2)
    writer.repair(scope, 3, IntentStep(arc, 1, 1))

    challenges = two_versions_over_seeds(writer.log, pack)

    # The base's repair pins session 3 to two days after the install, so
    # session 2 is a day after it: too soon for the refocus a top-up
    # mirrors, which comes two days or more after.
    assert _sessions(challenges) == {3}
    assert _reasons(challenges) == {PlacementRefusal.DATE_INFEASIBLE}


def test_a_retry_with_no_session_left_fails_and_so_does_the_candidate() -> None:
    writer = Writer()
    read_out_of_its_window(writer)

    outcome = construct_challenge(
        writer.log, CONDITION_UNASKED, NO_RESTARTS, TWO_VERSIONS, 0
    )

    points = window_points(writer.log)
    assert isinstance(outcome, NoCandidateLeft)
    assert outcome.report.placement_refusals == {
        PlacementRefusal.READ_WINDOW: points
    }
    assert (
        retries_at(outcome, Level.SESSION)
        == (
            Retry(
                Stage.CHALLENGE_CONSTRUCTION,
                Level.SESSION,
                PlacementRefusal.READ_WINDOW,
                Outcome.FAILED,
                changes_content=True,
            ),
        )
        * points
    )


def test_the_final_dates_meet_the_eta_a_top_up_mirrors() -> None:
    pack = condition_unasked(plain_intents(LATE_REFOCUS))
    base, _ = one_version_backbone()

    for challenge in two_versions_over_seeds(base, pack):
        (injection,) = challenge.injection_log
        sessions = challenge.merged_log.sessions
        installed, refocused = (
            sessions[1].date,
            sessions[injection.point.session].date,
        )

        assert installed is not None and refocused is not None
        assert (refocused - installed).days >= 20
