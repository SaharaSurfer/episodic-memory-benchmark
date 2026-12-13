from collections.abc import Callable, Sequence
from dataclasses import dataclass

from mbench.core.regeneration_log import Level, Outcome, Retry, Stage
from mbench.rendering.broker import RenderingFailure, SoftFailure
from mbench.rendering.checks import Rejection, SoftRejection
from mbench.rendering.session_so_far import AcceptedTurn


@dataclass(frozen=True)
class Rejected:
    """A reply that failed the per-turn checks."""

    text: str
    rejection: Rejection


@dataclass(frozen=True)
class Passed:
    """A reply that passed the per-turn checks, and how it reads."""

    accepted: AcceptedTurn
    # The first soft check it fails, or None.
    soft: SoftRejection | None
    text: str


type Verdict = Rejected | Passed

# The last reply asked for again and why, which the next attempt shows.
type Previous = tuple[str, Rejection | SoftRejection]

# One reply to the turn's request, or to its retry after the previous reply.
type Attempt = Callable[[Previous | None], Verdict]


@dataclass(frozen=True)
class Climbed[T]:
    """What a rung of the ladder ended on, with its records in order."""

    result: T
    retries: tuple[Retry, ...]


def climb_turn(
    attempt: Attempt, *, regenerations: int, soft_retries: int
) -> Climbed[AcceptedTurn | RenderingFailure]:
    """The turn's first accepted reply, or its last hard failure."""

    asked_again: list[RenderingFailure | SoftFailure] = []
    hard_failures: list[RenderingFailure] = []
    soft_left = soft_retries
    previous: Previous | None = None
    # A soft retry spends no attempt, so only the hard failures count.
    while len(hard_failures) < 1 + regenerations:
        verdict = attempt(previous)
        rejection: Rejection | SoftRejection
        if isinstance(verdict, Rejected):
            rejection = verdict.rejection
            hard_failures.append(rejection.reason)
        # Out of soft retries, a reply that passes is taken as it reads.
        elif verdict.soft is None or not soft_left:
            return Climbed(
                verdict.accepted, _turn_retries(asked_again, accepted=True)
            )
        else:
            rejection = verdict.soft
            soft_left -= 1
        asked_again.append(rejection.reason)
        previous = (verdict.text, rejection)

    return Climbed(
        hard_failures[-1], _turn_retries(asked_again, accepted=False)
    )


def rerender_session[T](
    render: Callable[[], Climbed[T | RenderingFailure]], *, rerenders: int
) -> Climbed[T | RenderingFailure]:
    """The session's render, rendered again on a failure up to the cap."""

    rendered = render()
    retries = rendered.retries
    for _ in range(rerenders):
        if not isinstance(rendered.result, RenderingFailure):
            break
        failure = rendered.result

        rendered = render()
        # The re-render's record precedes the re-render's own records, and
        # it succeeds when the render it asks for does.
        succeeded = not isinstance(rendered.result, RenderingFailure)
        retries += (_session_retry(failure, succeeded=succeeded),)
        retries += rendered.retries

    return Climbed(rendered.result, retries)


def _turn_retries(
    asked_again: Sequence[RenderingFailure | SoftFailure], *, accepted: bool
) -> tuple[Retry, ...]:
    """A record per reply a turn asked for again, accepted at the end or not."""

    # A retry succeeds when the attempt it asks for is accepted, so at most
    # the last one does.
    return tuple(
        Retry(
            Stage.RENDERING,
            Level.TURN,
            reason,
            Outcome.SUCCEEDED
            if accepted and at == len(asked_again) - 1
            else Outcome.FAILED,
            changes_content=False,
        )
        for at, reason in enumerate(asked_again)
    )


def _session_retry(reason: RenderingFailure, *, succeeded: bool) -> Retry:
    """The record of a session rendered again for its failed turn's reason."""

    return Retry(
        Stage.RENDERING,
        Level.SESSION,
        reason,
        Outcome.SUCCEEDED if succeeded else Outcome.FAILED,
        changes_content=False,
    )
