from collections.abc import Callable

import pytest

from mbench.core.regeneration_log import Level, Outcome, Retry, Stage
from mbench.rendering.broker import RenderingFailure, SoftFailure
from mbench.rendering.checks import Rejection, SoftRejection
from mbench.rendering.ladder import (
    Climbed,
    Passed,
    Previous,
    Rejected,
    Verdict,
    climb_turn,
    rerender_session,
)
from mbench.rendering.session_so_far import AcceptedTurn

MALFORMED = Rejection(RenderingFailure.MALFORMED_TURN, ())
FOREIGN = Rejection(RenderingFailure.FOREIGN_CITATION, ("d99",))
HEDGED = SoftRejection(SoftFailure.FACT_HEDGED, ("I think",))
ASKED = SoftRejection(SoftFailure.FACT_ASKED, ())

GOOD = AcceptedTurn("customer", "So, checking.", ("d1",))
UNSURE = AcceptedTurn("customer", "I think it's checking.", ("d1",))


class Attempts:
    """An attempt function answering with its verdicts, in order."""

    def __init__(self, *verdicts: Verdict) -> None:
        """Answer each attempt with the next verdict."""

        self._verdicts = list(verdicts)
        self.seen: list[Previous | None] = []

    def __call__(self, previous: Previous | None) -> Verdict:
        """The next verdict, after keeping what the attempt was shown."""

        self.seen.append(previous)

        return self._verdicts.pop(0)

    @property
    def left(self) -> int:
        """How many verdicts no attempt asked for."""

        return len(self._verdicts)


def test_a_turn_is_accepted_on_its_last_regeneration() -> None:
    attempts = Attempts(
        Rejected("not a turn", MALFORMED),
        Rejected("not a turn either", MALFORMED),
        Passed(GOOD, None, "good"),
    )

    climbed = climb_turn(attempts, regenerations=2, soft_retries=2)

    assert climbed == Climbed(
        GOOD,
        (
            _turn_retry(RenderingFailure.MALFORMED_TURN, Outcome.FAILED),
            _turn_retry(RenderingFailure.MALFORMED_TURN),
        ),
    )


def test_each_attempt_is_shown_only_the_last_rejected_reply_and_why() -> None:
    attempts = Attempts(
        Rejected("foreign", FOREIGN),
        Passed(UNSURE, HEDGED, "unsure"),
        Passed(GOOD, None, "good"),
    )

    climb_turn(attempts, regenerations=2, soft_retries=2)

    assert attempts.seen == [None, ("foreign", FOREIGN), ("unsure", HEDGED)]


def test_a_turn_out_of_regenerations_fails_with_its_last_reason() -> None:
    attempts = Attempts(
        Rejected("not a turn", MALFORMED),
        Rejected("not a turn", MALFORMED),
        Rejected("foreign", FOREIGN),
    )

    climbed = climb_turn(attempts, regenerations=2, soft_retries=2)

    # A record per rejected reply, and none succeeds.
    assert climbed == Climbed(
        RenderingFailure.FOREIGN_CITATION,
        (
            _turn_retry(RenderingFailure.MALFORMED_TURN, Outcome.FAILED),
            _turn_retry(RenderingFailure.MALFORMED_TURN, Outcome.FAILED),
            _turn_retry(RenderingFailure.FOREIGN_CITATION, Outcome.FAILED),
        ),
    )


def test_a_turn_accepted_at_once_has_no_record() -> None:
    climbed = climb_turn(
        Attempts(Passed(GOOD, None, "good")), regenerations=2, soft_retries=2
    )

    assert climbed == Climbed(GOOD, ())


def test_soft_retries_spend_no_attempt() -> None:
    # No hard attempt to spare: a soft retry that spent one would fail.
    attempts = Attempts(
        Passed(UNSURE, HEDGED, "unsure"),
        Passed(UNSURE, ASKED, "asked"),
        Passed(GOOD, None, "good"),
    )

    climbed = climb_turn(attempts, regenerations=0, soft_retries=2)

    assert climbed == Climbed(
        GOOD,
        (
            _turn_retry(SoftFailure.FACT_HEDGED, Outcome.FAILED),
            _turn_retry(SoftFailure.FACT_ASKED),
        ),
    )


def test_a_turn_out_of_soft_retries_is_accepted_as_it_reads() -> None:
    attempts = Attempts(
        Passed(UNSURE, HEDGED, "unsure"),
        Passed(UNSURE, HEDGED, "unsure"),
        Passed(UNSURE, HEDGED, "unsure"),
    )

    climbed = climb_turn(attempts, regenerations=2, soft_retries=2)

    assert climbed == Climbed(
        UNSURE,
        (
            _turn_retry(SoftFailure.FACT_HEDGED, Outcome.FAILED),
            _turn_retry(SoftFailure.FACT_HEDGED),
        ),
    )


def test_with_soft_retries_at_0_a_reply_reading_badly_is_accepted() -> None:
    climbed = climb_turn(
        Attempts(Passed(UNSURE, HEDGED, "unsure")),
        regenerations=2,
        soft_retries=0,
    )

    assert climbed == Climbed(UNSURE, ())


def test_a_hard_failure_after_a_soft_retry_spends_an_attempt() -> None:
    attempts = Attempts(
        Passed(UNSURE, HEDGED, "unsure"), Rejected("not a", MALFORMED)
    )

    climbed = climb_turn(attempts, regenerations=0, soft_retries=2)

    assert climbed == Climbed(
        RenderingFailure.MALFORMED_TURN,
        (
            _turn_retry(SoftFailure.FACT_HEDGED, Outcome.FAILED),
            _turn_retry(RenderingFailure.MALFORMED_TURN, Outcome.FAILED),
        ),
    )


def test_with_regenerations_at_0_one_bad_reply_fails_the_turn() -> None:
    attempts = Attempts(
        Rejected("not a turn", MALFORMED), Passed(GOOD, None, "good")
    )

    climbed = climb_turn(attempts, regenerations=0, soft_retries=2)

    assert climbed == Climbed(
        RenderingFailure.MALFORMED_TURN,
        (_turn_retry(RenderingFailure.MALFORMED_TURN, Outcome.FAILED),),
    )
    assert attempts.left == 1


def test_an_error_in_an_attempt_raises_through_the_ladder() -> None:
    error = RuntimeError("upstream overloaded")

    def failing(previous: Previous | None) -> Verdict:
        """Raise, as a client error does."""

        raise error

    with pytest.raises(RuntimeError) as raised:
        climb_turn(failing, regenerations=2, soft_retries=2)

    assert raised.value is error


def test_a_rerender_is_recorded_before_its_own_records_and_succeeds() -> None:
    render = _renders(
        Climbed(
            RenderingFailure.FOREIGN_CITATION,
            (_turn_retry(RenderingFailure.FOREIGN_CITATION, Outcome.FAILED),),
        ),
        Climbed(
            "customer: So, checking.", (_turn_retry(SoftFailure.FACT_HEDGED),)
        ),
    )

    climbed = rerender_session(render, rerenders=2)

    # The session's record takes the reason of the failed render.
    assert climbed == Climbed(
        "customer: So, checking.",
        (
            _turn_retry(RenderingFailure.FOREIGN_CITATION, Outcome.FAILED),
            _session_retry(RenderingFailure.FOREIGN_CITATION),
            _turn_retry(SoftFailure.FACT_HEDGED),
        ),
    )


def test_a_session_rendered_at_once_is_not_rendered_again() -> None:
    render = _renders(Climbed("customer: So, checking.", ()))

    climbed = rerender_session(render, rerenders=2)

    assert climbed == Climbed("customer: So, checking.", ())


def test_a_session_failing_past_its_rerenders_fails() -> None:
    turn_failed = _turn_retry(RenderingFailure.MALFORMED_TURN, Outcome.FAILED)
    failed = Climbed(RenderingFailure.MALFORMED_TURN, (turn_failed,))
    render = _renders(failed, failed, failed, Climbed("never asked for", ()))

    climbed = rerender_session(render, rerenders=2)

    assert climbed == Climbed(
        RenderingFailure.MALFORMED_TURN,
        (
            turn_failed,
            _session_retry(RenderingFailure.MALFORMED_TURN, Outcome.FAILED),
            turn_failed,
            _session_retry(RenderingFailure.MALFORMED_TURN, Outcome.FAILED),
            turn_failed,
        ),
    )


def test_with_rerenders_at_0_a_failed_render_fails_the_session() -> None:
    turn_failed = _turn_retry(RenderingFailure.MALFORMED_TURN, Outcome.FAILED)
    render = _renders(
        Climbed(RenderingFailure.MALFORMED_TURN, (turn_failed,)),
        Climbed("never asked for", ()),
    )

    climbed = rerender_session(render, rerenders=0)

    assert climbed == Climbed(RenderingFailure.MALFORMED_TURN, (turn_failed,))


def _renders(
    *renders: Climbed[str | RenderingFailure],
) -> Callable[[], Climbed[str | RenderingFailure]]:
    """A render function answering with its renders, in order."""

    left = list(renders)

    def render() -> Climbed[str | RenderingFailure]:
        """The next render."""

        return left.pop(0)

    return render


def _session_retry(
    reason: RenderingFailure, outcome: Outcome = Outcome.SUCCEEDED
) -> Retry:
    """A re-rendered session's record, which changes only wording."""

    return Retry(
        Stage.RENDERING, Level.SESSION, reason, outcome, changes_content=False
    )


def _turn_retry(
    reason: RenderingFailure | SoftFailure, outcome: Outcome = Outcome.SUCCEEDED
) -> Retry:
    """A turn asked for again, which changes only wording."""

    return Retry(
        Stage.RENDERING, Level.TURN, reason, outcome, changes_content=False
    )
