import pytest

from mbench.challenge.construction import (
    Challenge,
    NoCandidateLeft,
    PlacementRefusal,
    construct_challenge,
)
from mbench.core.records.ids import NodeId
from mbench.core.records.log import Log
from mbench.core.regeneration_log import Level, Outcome, Retry
from tests.challenge.building import (
    CONFIG,
    NO_RESTARTS,
    ONE_LURE,
    SEEDS,
    TWO_VERSIONS,
    given_up,
    near_edits,
    read_out_of_its_window,
    restarted,
    retries_at,
    three_versions_on_one,
    window_points,
    with_restarts,
)
from tests.challenge.writer import (
    CONDITION_UNASKED,
    WIDE_LOOKALIKE_PACK,
    Writer,
    crowded,
)
from tests.packs.base.pack import MAGNIFICATION
from tests.packs.base.values import SOUTH, WIDE_A2, WIDE_B1

# Enough restarts that a target lost to its draws, failing about one
# attempt in two, is all but never lost to all of them.
MANY = 30


def _rescued(restarts: tuple[Retry, ...]) -> bool:
    """Whether the target records are failed restarts, then one that built."""

    return bool(restarts) and restarts == (restarted(Outcome.FAILED),) * (
        len(restarts) - 1
    ) + (restarted(Outcome.SUCCEEDED),)


def _lost_without_restarts() -> list[int]:
    """The task seeds whose first shuffle leaves a top-up no session."""

    # A first top-up in session 3, the base's last, leaves the second none.
    return [
        seed
        for seed in range(SEEDS)
        if isinstance(three_versions_on_one(NO_RESTARTS, seed), NoCandidateLeft)
    ]


def test_a_target_lost_to_an_unlucky_shuffle_is_built_after_a_restart() -> None:
    lost = _lost_without_restarts()

    assert lost
    for seed in lost:
        # Each restart draws anew, so one that took session 2 first builds.
        challenge = three_versions_on_one(with_restarts(MANY), seed)

        assert isinstance(challenge, Challenge), seed
        assert [
            injection.point.session for injection in challenge.injection_log
        ] == [2, 3]
        assert _rescued(retries_at(challenge, Level.TARGET))


def test_a_lure_lost_to_an_unlucky_draw_is_built_after_a_restart() -> None:
    # A1's near edits are A2, B1 and C1, the first two taken: with one try,
    # the lure goes only where C1 is drawn first. The cell asks no top-up,
    # so only a restart drawing the lure's edits anew rescues it.
    base, _ = crowded(WIDE_A2, WIDE_B1)
    lost = [
        seed
        for seed in range(SEEDS)
        if isinstance(
            construct_challenge(
                base, WIDE_LOOKALIKE_PACK, near_edits(1), ONE_LURE, seed
            ),
            NoCandidateLeft,
        )
    ]

    assert lost
    for seed in lost:
        challenge = construct_challenge(
            base,
            WIDE_LOOKALIKE_PACK,
            near_edits(1, restarts=MANY),
            ONE_LURE,
            seed,
        )

        assert isinstance(challenge, Challenge), seed
        assert _rescued(retries_at(challenge, Level.TARGET))


def test_a_target_built_first_time_is_built_as_with_no_restarts() -> None:
    lost = _lost_without_restarts()

    for seed in range(SEEDS):
        if seed in lost:
            continue

        challenge = three_versions_on_one(CONFIG, seed)

        # The first attempt draws as one never restarted, and records none.
        assert challenge == three_versions_on_one(NO_RESTARTS, seed)
        assert retries_at(challenge, Level.TARGET) == ()
        assert Level.TARGET not in challenge.report.ladder_levels


@pytest.mark.parametrize("restarts", [0, CONFIG.challenge.restarts])
def test_a_target_failing_every_restart_is_refused_each_time_and_given_up(
    restarts: int,
) -> None:
    writer = Writer()
    read_out_of_its_window(writer)

    outcome = construct_challenge(
        writer.log,
        CONDITION_UNASKED,
        with_restarts(restarts),
        TWO_VERSIONS,
        0,
    )

    # The first attempt and each restart try every point of the window.
    points = window_points(writer.log)
    assert isinstance(outcome, NoCandidateLeft)
    assert outcome.report.placement_refusals == {
        PlacementRefusal.READ_WINDOW: points * (1 + restarts)
    }
    # No candidate is built after it, so its giving up failed too.
    assert retries_at(outcome, Level.TARGET) == (
        restarted(Outcome.FAILED),
    ) * restarts + (given_up(Outcome.FAILED),)
    # Each refused point is a session-level retry, in each attempt; each
    # restart and the giving up are target-level ones.
    assert outcome.report.ladder_levels == {
        Level.SESSION: points * (1 + restarts),
        Level.TARGET: restarts + 1,
    }


def _one_failing_one_fine() -> tuple[Log, NodeId, NodeId]:
    """A telescope whose top-up never fits, beside one whose top-up does."""

    writer = Writer()
    # The log is written in session order, so the one installed alone first.
    fine = writer.install(1, SOUTH)
    failing = read_out_of_its_window(writer)

    return writer.log, failing, fine


def test_after_the_last_restart_the_next_candidate_is_drawn() -> None:
    base, failing, fine = _one_failing_one_fine()
    restarts = CONFIG.challenge.restarts
    failing_first = 0

    for seed in range(SEEDS):
        outcome = construct_challenge(
            base, CONDITION_UNASKED, CONFIG, TWO_VERSIONS, seed
        )
        assert isinstance(outcome, Challenge), seed
        tried = [windows.pair for windows in outcome.report.read_windows]
        if tried[0] != (failing, MAGNIFICATION):
            continue
        failing_first += 1

        # The failing one is restarted, then given up for the next drawn,
        # which builds: its giving up succeeded.
        assert tried == [(failing, MAGNIFICATION), (fine, MAGNIFICATION)]
        assert retries_at(outcome, Level.TARGET) == (
            restarted(Outcome.FAILED),
        ) * restarts + (given_up(Outcome.SUCCEEDED),)

    assert failing_first
