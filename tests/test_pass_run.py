import multiprocessing
import signal
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from mbench.batch_directory import Pass, is_done, mark_done
from mbench.pass_run import (
    RunResult,
    TaskFailedError,
    TaskInterruptedError,
    Workers,
    run_items,
    run_pass,
)
from mbench.task import TaskPlace
from tests.batches import SIMPLEST
from tests.directory import files, write_files

FIRST = TaskPlace(SIMPLEST, 0)
SECOND = TaskPlace(SIMPLEST, 1)
THIRD = TaskPlace(SIMPLEST, 2)
FOURTH = TaskPlace(SIMPLEST, 3)
PLACES = (FIRST, SECOND, THIRD)
# Long enough for any gated job, short enough that a broken gate fails the
# test instead of hanging it.
GATE_TIMEOUT = 10


@pytest.fixture(params=["calling thread", "thread pool of one"])
def workers(request: pytest.FixtureRequest) -> Iterator[Workers | None]:
    """No executor, or a thread pool of one slot, which must run alike."""

    if request.param == "calling thread":
        yield None
    else:
        with ThreadPoolExecutor(1) as pool:
            yield Workers(pool, 1)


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
    workers: Workers | None,
) -> None:
    ran: list[TaskPlace] = []

    run_pass(tmp_path, Pass.RENDER, PLACES, _recording(ran), workers)

    assert ran == [FIRST, SECOND, THIRD]
    assert files(tmp_path) == {
        "tasks/8-1-latest-0-answerable-0/0/.render.done": b"",
        "tasks/8-1-latest-0-answerable-0/1/.render.done": b"",
        "tasks/8-1-latest-0-answerable-0/2/.render.done": b"",
    }


def test_a_place_done_for_the_pass_is_skipped(
    tmp_path: Path, workers: Workers | None
) -> None:
    # Done for another pass is not done for this one.
    mark_done(tmp_path, FIRST, Pass.BUILD)
    mark_done(tmp_path, SECOND, Pass.RENDER)
    ran: list[TaskPlace] = []

    run_pass(tmp_path, Pass.RENDER, PLACES, _recording(ran), workers)

    assert ran == [FIRST, THIRD]


# The first place's render and its build file, as a build stopped after its
# files but before its marker would leave them beside an earlier render.
UNMARKED_RENDER = {
    "tasks/8-1-latest-0-answerable-0/0/.render.done": b"",
    "tasks/8-1-latest-0-answerable-0/0/dialogue.jsonl": b"dialogue",
    "reports/8-1-latest-0-answerable-0/0.render.json": b"render",
}
UNMARKED_BUILD = {"tasks/8-1-latest-0-answerable-0/0/task.json": b"task"}
# The second place's render and its build marker.
MARKED = {
    "tasks/8-1-latest-0-answerable-0/1/.build.done": b"",
    "tasks/8-1-latest-0-answerable-0/1/.render.done": b"",
    "tasks/8-1-latest-0-answerable-0/1/dialogue.jsonl": b"dialogue",
    "reports/8-1-latest-0-answerable-0/1.render.json": b"render",
}


def test_a_build_run_removes_the_render_of_each_place_to_do_first(
    tmp_path: Path, workers: Workers | None
) -> None:
    write_files(tmp_path, {**UNMARKED_RENDER, **UNMARKED_BUILD, **MARKED})
    seen: list[dict[str, bytes]] = []

    run_pass(
        tmp_path,
        Pass.BUILD,
        (FIRST, SECOND),
        lambda place: seen.append(files(tmp_path)),
        workers,
    )

    # Gone before the job ran; the marked place's render kept.
    assert seen == [{**UNMARKED_BUILD, **MARKED}]
    assert files(tmp_path) == {
        **UNMARKED_BUILD,
        "tasks/8-1-latest-0-answerable-0/0/.build.done": b"",
        **MARKED,
    }


def test_a_render_run_removes_nothing(
    tmp_path: Path, workers: Workers | None
) -> None:
    # A built place, and an unrendered one beside a render's leftover files.
    write_files(tmp_path, {**UNMARKED_RENDER, **UNMARKED_BUILD, **MARKED})
    (tmp_path / "tasks/8-1-latest-0-answerable-0/0/.render.done").unlink()
    before = files(tmp_path)
    seen: list[dict[str, bytes]] = []

    run_pass(
        tmp_path,
        Pass.RENDER,
        (FIRST, SECOND),
        lambda place: seen.append(files(tmp_path)),
        workers,
    )

    assert seen == [before]
    assert files(tmp_path) == {
        **before,
        "tasks/8-1-latest-0-answerable-0/0/.render.done": b"",
    }


def test_a_run_returns_each_place_done_with_its_value_and_each_skipped(
    tmp_path: Path, workers: Workers | None
) -> None:
    mark_done(tmp_path, SECOND, Pass.RENDER)

    result = run_pass(
        tmp_path, Pass.RENDER, PLACES, lambda place: place.index * 10, workers
    )

    assert result == RunResult(
        done=((FIRST, 0), (THIRD, 20)), skipped=(SECOND,)
    )


def test_a_place_is_marked_only_once_its_job_has_returned(
    tmp_path: Path,
    workers: Workers | None,
) -> None:
    marked_while_running: list[bool] = []

    def job(place: TaskPlace) -> None:
        marked_while_running.append(is_done(tmp_path, place, Pass.BUILD))

    run_pass(tmp_path, Pass.BUILD, (FIRST,), job, workers)

    assert marked_while_running == [False]
    assert is_done(tmp_path, FIRST, Pass.BUILD)


def test_a_job_that_raises_stops_the_run_naming_its_place_unmarked(
    tmp_path: Path,
    workers: Workers | None,
) -> None:
    ran: list[TaskPlace] = []

    with pytest.raises(TaskFailedError) as raised:
        run_pass(
            tmp_path, Pass.RENDER, PLACES, _recording(ran, SECOND), workers
        )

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
    workers: Workers | None,
) -> None:
    failed = tmp_path / "failed"
    whole = tmp_path / "whole"
    with pytest.raises(TaskFailedError):
        run_pass(failed, Pass.RENDER, PLACES, _recording([], SECOND), workers)
    ran: list[TaskPlace] = []

    run_pass(failed, Pass.RENDER, PLACES, _recording(ran), workers)
    run_pass(whole, Pass.RENDER, PLACES, _recording([]), workers)

    assert ran == [SECOND, THIRD]
    assert files(failed) == files(whole)


def test_an_interrupt_inside_a_job_names_its_place(
    tmp_path: Path, workers: Workers | None
) -> None:
    def job(place: TaskPlace) -> None:
        if place == SECOND:
            raise KeyboardInterrupt

    with pytest.raises(TaskInterruptedError) as raised:
        run_pass(tmp_path, Pass.RENDER, PLACES, job, workers)

    assert raised.value.place == SECOND
    assert str(raised.value) == (
        "task 8-1-latest-0-answerable-0 index 1: interrupted"
    )
    assert not is_done(tmp_path, SECOND, Pass.RENDER)


def test_an_interrupt_while_a_place_is_marked_names_the_next(
    tmp_path: Path,
    workers: Workers | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ran: list[TaskPlace] = []
    marked: list[TaskPlace] = []

    # The first marking is interrupted before it writes.
    def interrupted_once(batch: Path, place: TaskPlace, pass_: Pass) -> None:
        marked.append(place)
        if len(marked) == 1:
            raise KeyboardInterrupt
        mark_done(batch, place, pass_)

    monkeypatch.setattr("mbench.pass_run.mark_done", interrupted_once)

    with pytest.raises(TaskInterruptedError) as raised:
        run_pass(tmp_path, Pass.RENDER, PLACES, _recording(ran), workers)

    assert raised.value.place == SECOND
    assert ran == [FIRST]
    assert files(tmp_path) == {
        "tasks/8-1-latest-0-answerable-0/0/.render.done": b"",
    }


class _SecondJobWatched(ThreadPoolExecutor):
    """A thread pool that sets an event once its second job is done."""

    def __init__(self, threads: int) -> None:
        """Start the pool with no job handed to it yet."""

        super().__init__(threads)
        self.second_done = threading.Event()
        self._handed = 0

    def submit(  # type: ignore[override]
        self, fn: Callable[..., None], /, *args: Any, **kwargs: Any
    ) -> Future[None]:
        """Hand the pool a job, watching it if it is the second."""

        future = super().submit(fn, *args, **kwargs)
        self._handed += 1
        if self._handed == 2:
            future.add_done_callback(lambda _: self.second_done.set())
        return future


def test_the_first_failure_in_batch_order_is_raised_whichever_came_first(
    tmp_path: Path,
) -> None:
    ran: list[TaskPlace] = []

    with _SecondJobWatched(2) as pool:
        # The first place fails only once the second has failed.
        def job(place: TaskPlace) -> None:
            ran.append(place)
            if place == FIRST:
                assert pool.second_done.wait(GATE_TIMEOUT)
                raise ValueError("no amount")
            if place == SECOND:
                raise ValueError("no date")

        with pytest.raises(TaskFailedError) as raised:
            run_pass(tmp_path, Pass.RENDER, PLACES, job, Workers(pool, 2))

    assert str(raised.value) == (
        "task 8-1-latest-0-answerable-0 index 0: ValueError: no amount"
    )
    assert THIRD not in ran
    assert files(tmp_path) == {}


def test_after_a_failure_none_starts_and_the_running_finish_marked(
    tmp_path: Path,
) -> None:
    failed = tmp_path / "failed"
    whole = tmp_path / "whole"
    ran: list[TaskPlace] = []

    with _SecondJobWatched(2) as pool:
        # The first place is still running when the second fails.
        def job(place: TaskPlace) -> None:
            ran.append(place)
            if place == FIRST:
                assert pool.second_done.wait(GATE_TIMEOUT)
            if place == SECOND:
                raise ValueError("no date")

        with pytest.raises(TaskFailedError) as raised:
            run_pass(failed, Pass.RENDER, PLACES, job, Workers(pool, 2))

    assert raised.value.place == SECOND
    assert set(ran) == {FIRST, SECOND}
    assert files(failed) == {
        "tasks/8-1-latest-0-answerable-0/0/.render.done": b"",
    }

    # Resumed with a later place marked and an earlier one not, it does the
    # rest and ends as a run that never failed.
    with ThreadPoolExecutor(2) as threads:
        resumed = Workers(threads, 2)
        run_pass(failed, Pass.RENDER, PLACES, _recording([]), resumed)
        run_pass(whole, Pass.RENDER, PLACES, _recording([]), resumed)

    assert files(failed) == files(whole)


def test_a_run_on_an_executor_returns_the_places_in_batch_order(
    tmp_path: Path,
) -> None:
    with _SecondJobWatched(2) as pool:
        # The first place returns only once the second has.
        def job(place: TaskPlace) -> str:
            if place == FIRST:
                assert pool.second_done.wait(GATE_TIMEOUT)
            return f"value {place.index}"

        result = run_pass(tmp_path, Pass.RENDER, PLACES, job, Workers(pool, 2))

    assert result == RunResult(
        done=((FIRST, "value 0"), (SECOND, "value 1"), (THIRD, "value 2")),
        skipped=(),
    )


def test_no_more_jobs_run_at_once_than_there_are_slots(tmp_path: Path) -> None:
    lock = threading.Lock()
    running = 0
    most = 0
    # Each job waits for a second beside it, so two slots run two at once.
    pair = threading.Barrier(2, timeout=GATE_TIMEOUT)

    def job(place: TaskPlace) -> None:
        nonlocal running, most
        with lock:
            running += 1
            most = max(most, running)
        pair.wait()
        with lock:
            running -= 1

    # The pool has threads to spare: the slots are what limit the run.
    with ThreadPoolExecutor(4) as pool:
        run_pass(
            tmp_path,
            Pass.RENDER,
            (FIRST, SECOND, THIRD, FOURTH),
            job,
            Workers(pool, 2),
        )

    assert most == 2


@pytest.fixture
def interrupt_handled(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[threading.Event]:
    """An event set as the main thread takes an interrupt, which it raises."""

    handled = threading.Event()

    def handle(signum: int, frame: object) -> None:
        handled.set()
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGINT, handle)
    yield handled
    signal.signal(signal.SIGINT, previous)


@pytest.fixture
def two_threads() -> Iterator[ThreadPoolExecutor]:
    """A thread pool of two whose threads have both started.

    So handing it a job starts no thread, which the main thread would wait
    on, and an interrupt can find the run only waiting on its jobs.
    """

    both = threading.Barrier(2, timeout=GATE_TIMEOUT)
    with ThreadPoolExecutor(2) as pool:
        for future in [pool.submit(both.wait), pool.submit(both.wait)]:
            future.result()
        yield pool


def _interrupting(handled: threading.Event) -> Callable[[TaskPlace], None]:
    """A job that, on the first place, interrupts the main thread.

    It does so once the second has started, which runs until the interrupt
    is handled: the run is then waiting on both.
    """

    main = threading.main_thread().ident
    assert main is not None
    second_started = threading.Event()

    def job(place: TaskPlace) -> None:
        if place == FIRST:
            assert second_started.wait(GATE_TIMEOUT)
            signal.pthread_kill(main, signal.SIGINT)
        elif place == SECOND:
            second_started.set()
            assert handled.wait(GATE_TIMEOUT)

    return job


def test_an_interrupt_while_waiting_names_the_first_place_not_started(
    tmp_path: Path,
    interrupt_handled: threading.Event,
    two_threads: ThreadPoolExecutor,
) -> None:
    job = _interrupting(interrupt_handled)

    with pytest.raises(TaskInterruptedError) as raised:
        run_pass(tmp_path, Pass.RENDER, PLACES, job, Workers(two_threads, 2))

    assert raised.value.place == THIRD
    assert files(tmp_path) == {
        "tasks/8-1-latest-0-answerable-0/0/.render.done": b"",
        "tasks/8-1-latest-0-answerable-0/1/.render.done": b"",
    }


def test_an_interrupt_once_every_place_has_started_stops_nothing(
    tmp_path: Path,
    interrupt_handled: threading.Event,
    two_threads: ThreadPoolExecutor,
) -> None:
    job = _interrupting(interrupt_handled)

    run_pass(
        tmp_path, Pass.RENDER, (FIRST, SECOND), job, Workers(two_threads, 2)
    )

    assert interrupt_handled.is_set()
    assert files(tmp_path) == {
        "tasks/8-1-latest-0-answerable-0/0/.render.done": b"",
        "tasks/8-1-latest-0-answerable-0/1/.render.done": b"",
    }


def _write_ran(directory: Path, place: TaskPlace) -> None:
    """A job a spawned process can run: it writes a file named for the place."""

    (directory / f"ran-{place.index}").write_text("")


def test_a_spawned_process_pool_does_and_marks_each_place(
    tmp_path: Path,
) -> None:
    job = partial(_write_ran, tmp_path)

    with ProcessPoolExecutor(2, multiprocessing.get_context("spawn")) as pool:
        run_pass(tmp_path, Pass.RENDER, PLACES, job, Workers(pool, 2))

    assert files(tmp_path) == {
        "ran-0": b"",
        "ran-1": b"",
        "ran-2": b"",
        "tasks/8-1-latest-0-answerable-0/0/.render.done": b"",
        "tasks/8-1-latest-0-answerable-0/1/.render.done": b"",
        "tasks/8-1-latest-0-answerable-0/2/.render.done": b"",
    }


def test_the_loop_runs_over_any_items_with_the_callers_done_test_and_mark(
    workers: Workers | None,
) -> None:
    done = {"b"}
    ran: list[str] = []

    def job(item: str) -> str:
        ran.append(item)
        if item == "d":
            raise ValueError("no answer")
        return item.upper()

    with pytest.raises(TaskFailedError) as raised:
        run_items(
            ["a", "b", "c", "d", "e"],
            lambda item: item in done,
            done.add,
            job,
            workers,
            lambda item: f"unit {item}",
        )

    assert raised.value.item == "d"
    assert str(raised.value) == "unit d: ValueError: no answer"
    assert ran == ["a", "c", "d"]
    assert done == {"a", "b", "c"}

    result = run_items(
        ["a", "b", "c", "d", "e"],
        lambda item: item in done,
        done.add,
        str.upper,
        workers,
        lambda item: f"unit {item}",
    )

    assert result == RunResult(
        done=(("d", "D"), ("e", "E")), skipped=("a", "b", "c")
    )


def test_workers_with_no_slot_are_refused() -> None:
    with ThreadPoolExecutor(1) as pool:
        with pytest.raises(ValueError) as raised:
            Workers(pool, 0)

    assert str(raised.value) == "0 slots: at least one is needed"
