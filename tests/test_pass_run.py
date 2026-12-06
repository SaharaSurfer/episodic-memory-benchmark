from collections.abc import Callable
from pathlib import Path

import pytest

from mbench.batch_directory import Pass, is_done, mark_done
from mbench.pass_run import TaskFailedError, TaskInterruptedError, run_pass
from mbench.task import TaskPlace
from tests.batches import SIMPLEST
from tests.directory import files

FIRST = TaskPlace(SIMPLEST, 0)
SECOND = TaskPlace(SIMPLEST, 1)
THIRD = TaskPlace(SIMPLEST, 2)
PLACES = (FIRST, SECOND, THIRD)


def _recording(
    ran: list[TaskPlace], raising: TaskPlace | None = None
) -> Callable[[TaskPlace], None]:
    """A job that records each place it runs on, and raises on the one named."""

    def job(place: TaskPlace) -> None:
        ran.append(place)
        if place == raising:
            raise ValueError("no date")

    return job


def test_the_job_runs_on_each_place_in_order_and_each_is_marked(
    tmp_path: Path,
) -> None:
    ran: list[TaskPlace] = []

    run_pass(tmp_path, Pass.RENDER, PLACES, _recording(ran), None)

    assert ran == [FIRST, SECOND, THIRD]
    assert files(tmp_path) == {
        "tasks/8-1-latest-0-answerable-0/0/.render.done": b"",
        "tasks/8-1-latest-0-answerable-0/1/.render.done": b"",
        "tasks/8-1-latest-0-answerable-0/2/.render.done": b"",
    }


def test_a_place_done_for_the_pass_is_skipped(tmp_path: Path) -> None:
    # Done for another pass is not done for this one.
    mark_done(tmp_path, FIRST, Pass.BUILD)
    mark_done(tmp_path, SECOND, Pass.RENDER)
    ran: list[TaskPlace] = []

    run_pass(tmp_path, Pass.RENDER, PLACES, _recording(ran), None)

    assert ran == [FIRST, THIRD]


def test_a_place_is_marked_only_once_its_job_has_returned(
    tmp_path: Path,
) -> None:
    marked_while_running: list[bool] = []

    def job(place: TaskPlace) -> None:
        marked_while_running.append(is_done(tmp_path, place, Pass.BUILD))

    run_pass(tmp_path, Pass.BUILD, (FIRST,), job, None)

    assert marked_while_running == [False]
    assert is_done(tmp_path, FIRST, Pass.BUILD)


def test_a_job_that_raises_stops_the_run_naming_its_place_unmarked(
    tmp_path: Path,
) -> None:
    ran: list[TaskPlace] = []

    with pytest.raises(TaskFailedError) as raised:
        run_pass(tmp_path, Pass.RENDER, PLACES, _recording(ran, SECOND), None)

    assert raised.value.place == SECOND
    assert str(raised.value) == (
        "task 8-1-latest-0-answerable-0 index 1: ValueError: no date"
    )
    assert ran == [FIRST, SECOND]
    assert [is_done(tmp_path, place, Pass.RENDER) for place in PLACES] == [
        True,
        False,
        False,
    ]


def test_a_run_made_again_after_a_failure_equals_one_that_never_failed(
    tmp_path: Path,
) -> None:
    failed = tmp_path / "failed"
    whole = tmp_path / "whole"
    with pytest.raises(TaskFailedError):
        run_pass(failed, Pass.RENDER, PLACES, _recording([], SECOND), None)
    ran: list[TaskPlace] = []

    run_pass(failed, Pass.RENDER, PLACES, _recording(ran), None)
    run_pass(whole, Pass.RENDER, PLACES, _recording([]), None)

    assert ran == [SECOND, THIRD]
    assert files(failed) == files(whole)


def test_an_interrupt_inside_a_job_names_its_place(tmp_path: Path) -> None:
    def job(place: TaskPlace) -> None:
        if place == SECOND:
            raise KeyboardInterrupt

    with pytest.raises(TaskInterruptedError) as raised:
        run_pass(tmp_path, Pass.RENDER, PLACES, job, None)

    assert raised.value.place == SECOND
    assert str(raised.value) == (
        "task 8-1-latest-0-answerable-0 index 1: interrupted"
    )
    assert not is_done(tmp_path, SECOND, Pass.RENDER)
