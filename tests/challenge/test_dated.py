import datetime
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from functools import cache
from random import Random

import pytest

from mbench.challenge import construction
from mbench.challenge.construction import (
    Challenge,
    NoCandidateLeft,
    TargetFailure,
    construct_challenge,
)
from mbench.challenge.cue import CueForm, DatedCue, cue_forms, drawn_cue
from mbench.challenge.draw import DatedPosition, dated_position
from mbench.challenge.spec import Mode
from mbench.core.records.ids import NodeId
from mbench.core.records.log import Log, SessionRow
from mbench.core.regeneration_log import Level, Outcome, Retry, Stage
from tests.challenge.building import (
    CONFIG,
    FOUR_VERSIONS,
    ONE_VERSION,
    TWO_VERSIONS,
    built,
    built_unless_placement_ran_out,
    retries_at,
)
from tests.challenge.writer import (
    FOCAL_LENGTH_PACK,
    Writer,
    focal_length_backbone,
)
from tests.packs.base.samplers import FOCAL_LENGTH

# Task seeds a draw's outcomes are gathered over.
SEEDS = 60

DATED_FOUR = replace(FOUR_VERSIONS, mode=Mode.DATED)


@cache
def _four_versions_over_seeds() -> tuple[NodeId, tuple[Challenge, ...]]:
    """The refitted telescope, and its four focal lengths asked dated."""

    # The backbone gives the pair all four, so nothing is topped up and the
    # chain is the same on every seed.
    base, scope = focal_length_backbone(700, 800, 900)

    return scope, tuple(
        built(base, DATED_FOUR, pack=FOCAL_LENGTH_PACK, task_seed=seed)
        for seed in range(SEEDS)
    )


def _gold_index(challenge: Challenge, scope: NodeId) -> int:
    """The index of the node gold is on the telescope's focal length chain."""

    # Only the refitted telescope's focal length holds several values.
    assert challenge.target_spec.selector.relation == FOCAL_LENGTH
    chain = challenge.g_noisy.update_chain((scope, FOCAL_LENGTH))
    (index,) = (
        index
        for index, node in enumerate(chain)
        if node.value == challenge.evaluation_key.gold
    )

    return index


def _gold_session(challenge: Challenge, scope: NodeId) -> int:
    """The session of the node gold is."""

    chain = challenge.g_noisy.update_chain((scope, FOCAL_LENGTH))
    node = chain[_gold_index(challenge, scope)]

    return challenge.g_noisy.occurred_in(node.id)


def test_the_reported_position_is_where_gold_is_on_the_chain() -> None:
    scope, challenges = _four_versions_over_seeds()

    indices = Counter(_gold_index(challenge, scope) for challenge in challenges)

    # Every version is asked, both inner ones as the middle.
    assert set(indices) == {0, 1, 2, 3}
    for challenge in challenges:
        assert challenge.report.dated_position is dated_position(
            _gold_index(challenge, scope), 4
        )


def test_the_cue_is_the_exact_date_of_gold_s_session_its_evidence() -> None:
    scope, challenges = _four_versions_over_seeds()

    for challenge in challenges:
        asked_in = _gold_session(challenge, scope)
        date = challenge.merged_log.sessions[asked_in].date
        assert date is not None

        # The backbone re-says no focal length, so it is said once.
        assert challenge.target_spec.cue == DatedCue(CueForm.EXACT, date)
        assert challenge.evaluation_key.evidence == (asked_in,)


def test_a_version_a_top_up_writes_is_asked_by_its_session() -> None:
    # The backbone gives the pair two values; top-ups write the other two.
    base, scope = focal_length_backbone(700)
    challenges = [
        challenge
        for seed in range(SEEDS)
        if (
            challenge := built_unless_placement_ran_out(
                base, DATED_FOUR, pack=FOCAL_LENGTH_PACK, task_seed=seed
            )
        )
        is not None
    ]

    topped_up = [
        challenge
        for challenge in challenges
        if _gold_index(challenge, scope) >= 2
    ]
    assert topped_up
    for challenge in topped_up:
        asked_in = _gold_session(challenge, scope)
        date = challenge.merged_log.sessions[asked_in].date
        assert date is not None

        assert challenge.target_spec.cue == DatedCue(CueForm.EXACT, date)
        assert challenge.evaluation_key.evidence == (asked_in,)


def test_the_latest_mode_asks_the_last_version_with_no_cue() -> None:
    base, _ = focal_length_backbone(700)

    # The latest mode draws nothing for the version asked, so one seed
    # stands for all.
    challenge = built(base, TWO_VERSIONS, pack=FOCAL_LENGTH_PACK)

    assert challenge.target_spec.cue is None
    assert challenge.report.dated_position is DatedPosition.LAST


def _dated(log: Log, *days: int) -> Log:
    """The log with session n dated the nth day after New Year 2022."""

    start = datetime.date(2022, 1, 1)
    rows = {
        index: SessionRow(index, date=start + datetime.timedelta(day))
        for index, day in enumerate(days, start=1)
    }

    return replace(log, sessions=rows)


def _three_sessions() -> Log:
    """A telescope written in sessions 1, 2 and 3."""

    writer = Writer()
    scope = writer.install(1)
    writer.read(scope, 2)
    writer.read(scope, 3)

    return writer.log


def test_two_sessions_on_one_date_give_neither_an_exact_date() -> None:
    log = _dated(_three_sessions(), 0, 5, 5)

    assert cue_forms(log, 2) == ()
    assert cue_forms(log, 3) == ()
    assert cue_forms(log, 1) == (
        DatedCue(CueForm.EXACT, datetime.date(2022, 1, 1)),
    )


def test_an_undated_session_has_no_form_to_name_it_by() -> None:
    # The writer leaves every session undated.
    with pytest.raises(ValueError, match="session 2 of the log is not dated"):
        cue_forms(_three_sessions(), 2)


def test_a_cue_is_drawn_just_when_a_form_picks_out_the_session() -> None:
    log = _dated(_three_sessions(), 0, 5, 5)

    assert drawn_cue(log, 2, Random(0)) is None
    assert drawn_cue(log, 1, Random(0)) == DatedCue(
        CueForm.EXACT, datetime.date(2022, 1, 1)
    )


DATED_ONE = replace(ONE_VERSION, mode=Mode.DATED)


def _on_one_date(log: Log) -> Log:
    """The log with every session on its first session's date."""

    first = log.sessions[1].date

    return replace(
        log,
        sessions={
            index: replace(row, date=first)
            for index, row in log.sessions.items()
        },
    )


def _dating_on_one_date(
    monkeypatch: pytest.MonkeyPatch, times: int | None
) -> None:
    """Make construction's dating put every session on one date.

    For that many calls first, or for every call if None.
    """

    # Read off the namespace: construction uses its dating, not exports it.
    real: Callable[..., Log] = vars(construction)["dated"]
    calls = 0

    def dated(*args: object) -> Log:
        nonlocal calls
        calls += 1
        log = real(*args)
        if times is not None and calls > times:
            return log
        return _on_one_date(log)

    # Construction's own dating never gives two sessions one date: each gap
    # is a day at least.
    monkeypatch.setattr(construction, "dated", dated)


def _no_cue_form(outcome: Outcome) -> Retry:
    """The record of a target given up as no cue form names its session."""

    return Retry(
        Stage.CHALLENGE_CONSTRUCTION,
        Level.TARGET,
        TargetFailure.NO_CUE_FORM,
        outcome,
        changes_content=True,
    )


def test_a_target_whose_session_no_form_names_is_given_up_for_the_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _dating_on_one_date(monkeypatch, times=1)
    base, _ = focal_length_backbone()

    challenge = construct_challenge(
        base, FOCAL_LENGTH_PACK, CONFIG, DATED_ONE, 0
    )

    # The next candidate drawn is dated apart, and built.
    assert isinstance(challenge, Challenge)
    assert challenge.target_spec.cue is not None
    assert len(challenge.report.read_windows) == 2
    assert retries_at(challenge, Level.TARGET) == (
        _no_cue_form(Outcome.SUCCEEDED),
    )


def test_no_candidate_is_left_when_no_session_is_named_by_any_form(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _dating_on_one_date(monkeypatch, times=None)
    base, _ = focal_length_backbone()

    outcome = construct_challenge(base, FOCAL_LENGTH_PACK, CONFIG, DATED_ONE, 0)

    assert isinstance(outcome, NoCandidateLeft)
    tried = len(outcome.report.read_windows)
    assert tried > 1
    assert (
        retries_at(outcome, Level.TARGET)
        == (_no_cue_form(Outcome.FAILED),) * tried
    )
