import pytest

from mbench.core.regeneration_log import (
    Level,
    Outcome,
    RegenerationRecord,
    Retry,
    Stage,
)
from mbench.rendering.checks import RenderingFailure
from mbench.rendering.renderer import (
    Rendered,
    RenderFailed,
    regeneration_records,
)

# A turn said again, then a session re-rendered to no avail.
TURN_RETRY = Retry(
    Stage.RENDERING,
    Level.TURN,
    RenderingFailure.MALFORMED_TURN,
    Outcome.SUCCEEDED,
    changes_content=False,
)
SESSION_RETRY = Retry(
    Stage.RENDERING,
    Level.SESSION,
    RenderingFailure.VALUE_NOT_VERBATIM,
    Outcome.FAILED,
    changes_content=False,
)


def test_a_rendered_tasks_records_are_its_retries_stamped_with_the_task() -> (
    None
):
    rendered = Rendered(
        sessions=("A: hi",),
        retries=(TURN_RETRY, SESSION_RETRY),
        models=("m",),
    )

    assert regeneration_records("task 3", rendered) == (
        RegenerationRecord(
            task="task 3",
            retry=Retry(
                stage=Stage.RENDERING,
                level=Level.TURN,
                reason=RenderingFailure.MALFORMED_TURN,
                outcome=Outcome.SUCCEEDED,
                changes_content=False,
            ),
        ),
        RegenerationRecord(
            task="task 3",
            retry=Retry(
                stage=Stage.RENDERING,
                level=Level.SESSION,
                reason=RenderingFailure.VALUE_NOT_VERBATIM,
                outcome=Outcome.FAILED,
                changes_content=False,
            ),
        ),
    )


def test_a_rendered_task_with_no_retry_has_no_record() -> None:
    rendered = Rendered(sessions=("A: hi",), retries=(), models=("m",))

    assert regeneration_records("task 3", rendered) == ()


def test_a_render_failed_task_ends_on_a_task_record_of_the_last_reason() -> (
    None
):
    failed = RenderFailed(retries=(TURN_RETRY, SESSION_RETRY), models=("m",))

    assert regeneration_records("task 3", failed) == (
        RegenerationRecord(
            task="task 3",
            retry=Retry(
                stage=Stage.RENDERING,
                level=Level.TURN,
                reason=RenderingFailure.MALFORMED_TURN,
                outcome=Outcome.SUCCEEDED,
                changes_content=False,
            ),
        ),
        RegenerationRecord(
            task="task 3",
            retry=Retry(
                stage=Stage.RENDERING,
                level=Level.SESSION,
                reason=RenderingFailure.VALUE_NOT_VERBATIM,
                outcome=Outcome.FAILED,
                changes_content=False,
            ),
        ),
        RegenerationRecord(
            task="task 3",
            retry=Retry(
                stage=Stage.RENDERING,
                level=Level.TASK,
                reason=RenderingFailure.VALUE_NOT_VERBATIM,
                outcome=Outcome.FAILED,
                changes_content=True,
            ),
        ),
    )


def test_a_render_failure_with_no_retry_is_refused() -> None:
    with pytest.raises(
        ValueError, match="a render failure with no retry to give its reason"
    ):
        RenderFailed(retries=(), models=("m",))
