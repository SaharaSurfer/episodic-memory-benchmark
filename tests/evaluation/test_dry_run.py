import shutil
from pathlib import Path

import pytest

from mbench.batch_directory import metadata
from mbench.build_pass import write_batch
from mbench.core.llm_client.recording import RecordingClient, cassette_file
from mbench.evaluation.dry_run import (
    DryRun,
    SubjectEstimate,
    dry_run,
    dry_run_text,
)
from mbench.evaluation.evaluation_config import (
    CallPath,
    EvaluationConfig,
    StoppingRule,
    SubjectSettings,
)
from mbench.evaluation.run import evaluate_batch
from mbench.evaluation.run_directory import remove_answers
from mbench.evaluation.subject_texts import SubjectTexts, load_subject_texts
from mbench.evaluation.units import Unit
from mbench.render_pass import render_batch
from mbench.startup import COMMITTED_CONFIG, Benchmark, load_benchmark
from mbench.task import BatchParameters, TaskPlace
from tests.batches import (
    REFUSED,
    REFUSED_NAME,
    SIMPLEST,
    SIMPLEST_NAME,
    SIMPLEST_PLACES,
    write_mixed_batch,
)
from tests.core.llm_client.fake_client import FakeClient, echo
from tests.directory import files
from tests.renderers import FailingStubRenderer, StubRenderer

BATCH_SEED = 7

# Each task's five user messages, in condition order, are of these sizes:
# the first's 418, 2,983, 588, 15,329 and 905 bytes, the second's 418,
# 4,213, 584, 17,944 and 891.
BATCH_BYTES = 44_273
LARGEST = 17_944
LIMIT = 400_000


def _subject(name: str) -> SubjectSettings:
    """A Subject of that name, on a model of the same name."""

    return SubjectSettings(
        name=name,
        model=f"maker/{name}",
        provider="maker",
        card={},
        sampling={"temperature": 0.6},
        path=CallPath.SYNC,
        request_bytes=LIMIT,
        input_price=0.05,
        output_price=0.16,
    )


# Listed small before big, so the Subjects' order is the config's, not the
# names'.
CONFIG = EvaluationConfig(
    subjects=(_subject("small-1"), _subject("big")),
    stopping_rule=StoppingRule(
        big="big",
        small=("small-1",),
        floor=0.1,
        ceiling=0.9,
        alpha=0.05,
        gap=10,
    ),
)


@pytest.fixture(scope="module")
def benchmark() -> Benchmark:
    """The committed benchmark, on the finance pack."""

    return load_benchmark(COMMITTED_CONFIG)


@pytest.fixture(scope="module")
def texts() -> SubjectTexts:
    """The committed Subject-facing texts."""

    return load_subject_texts()


@pytest.fixture(scope="module")
def rendered(
    benchmark: Benchmark, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """A batch of one cell's two filled tasks, built and rendered."""

    out = tmp_path_factory.mktemp("rendered") / "batch"
    write_batch(benchmark, BatchParameters(BATCH_SEED, (SIMPLEST,), 2), out)
    render_batch(
        benchmark,
        out,
        None,
        StubRenderer(benchmark.config.broker),
        RecordingClient(FakeClient(echo), out.parent / "render-store"),
    )

    return out


@pytest.fixture
def batch(rendered: Path, tmp_path: Path) -> Path:
    """A copy of the rendered batch, for the test to evaluate."""

    return Path(shutil.copytree(rendered, tmp_path / "batch"))


def _evaluated(
    benchmark: Benchmark,
    texts: SubjectTexts,
    batch: Path,
    run: Path,
    store: Path,
) -> None:
    """Evaluate the batch on the test's Subjects into the run, via echo."""

    evaluate_batch(
        benchmark,
        CONFIG,
        texts,
        batch,
        run,
        RecordingClient(FakeClient(echo), store),
    )


def _estimate(
    subject: str,
    done: int = 0,
    recorded: int = 0,
    to_make: int = 0,
    sent: int = 0,
    largest: int | None = None,
) -> SubjectEstimate:
    """The Subject's estimate, its limit the test config's."""

    return SubjectEstimate(
        subject=subject,
        units_done=done,
        calls_recorded=recorded,
        calls_to_make=to_make,
        bytes_to_send=sent,
        largest_request=largest,
        request_limit=LIMIT,
    )


def test_on_a_fresh_run_every_call_is_to_make_and_every_byte_to_send(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"

    estimate = dry_run(benchmark, CONFIG, texts, batch, run, store)

    assert estimate == DryRun(
        subjects=tuple(
            _estimate(name, to_make=10, sent=BATCH_BYTES, largest=LARGEST)
            for name in ("small-1", "big")
        ),
        unfilled=(),
        render_failed=(),
    )
    assert not run.exists()
    assert not store.exists()


def test_after_a_full_run_nothing_is_to_make(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    _evaluated(benchmark, texts, batch, run, store)

    estimate = dry_run(benchmark, CONFIG, texts, batch, run, store)

    assert estimate.subjects == (
        _estimate("small-1", done=2),
        _estimate("big", done=2),
    )


def test_calls_its_cassette_holds_are_recorded_and_the_rest_to_make(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    run, store = tmp_path / "run", tmp_path / "store"
    _evaluated(benchmark, texts, batch, run, store)
    # The second task's big unit answered and recorded its first three
    # conditions only: closed book and both oracles.
    remove_answers(run, Unit(SIMPLEST_PLACES[1], "big"))
    seed = metadata(batch, SIMPLEST_PLACES[1]).task_seed
    cassette = cassette_file(store, f"{seed}/evaluate/big")
    lines = cassette.read_text().splitlines(keepends=True)
    cassette.write_text("".join(lines[:3]))
    before = files(tmp_path)

    estimate = dry_run(benchmark, CONFIG, texts, batch, run, store)

    # The graph and dialogue full contexts are left: 17,944 and 891 bytes.
    assert estimate.subjects == (
        _estimate("small-1", done=2),
        _estimate(
            "big", done=1, recorded=3, to_make=2, sent=18_835, largest=17_944
        ),
    )
    assert files(tmp_path) == before


def test_a_strict_replay_store_into_a_fresh_run_has_every_call_recorded(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    store = tmp_path / "store"
    _evaluated(benchmark, texts, batch, tmp_path / "first", store)

    estimate = dry_run(
        benchmark, CONFIG, texts, batch, tmp_path / "second", store
    )

    assert estimate.subjects == tuple(
        _estimate(name, recorded=10, largest=LARGEST)
        for name in ("small-1", "big")
    )


def test_the_subjects_named_are_estimated_alone(
    benchmark: Benchmark, texts: SubjectTexts, batch: Path, tmp_path: Path
) -> None:
    estimate = dry_run(
        benchmark,
        CONFIG,
        texts,
        batch,
        tmp_path / "run",
        tmp_path / "store",
        subjects=["big"],
    )

    assert estimate.subjects == (
        _estimate("big", to_make=10, sent=BATCH_BYTES, largest=LARGEST),
    )


@pytest.fixture(scope="module")
def mixed(
    benchmark: Benchmark, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """A filled cell and an unfilled one, its second filled task failed."""

    out = tmp_path_factory.mktemp("mixed") / "batch"
    write_mixed_batch(benchmark, out, BATCH_SEED)
    failing = metadata(out, SIMPLEST_PLACES[1]).ended_on_scenario_seed
    assert failing is not None
    render_batch(
        benchmark,
        out,
        None,
        FailingStubRenderer(benchmark.config.broker, frozenset({failing})),
        RecordingClient(FakeClient(echo), out.parent / "render-store"),
    )

    return out


def test_the_tasks_left_out_are_named_and_not_counted(
    benchmark: Benchmark, texts: SubjectTexts, mixed: Path, tmp_path: Path
) -> None:
    estimate = dry_run(
        benchmark, CONFIG, texts, mixed, tmp_path / "run", tmp_path / "store"
    )

    assert estimate == DryRun(
        subjects=tuple(
            # The first task's five messages alone.
            _estimate(name, to_make=5, sent=20_223, largest=15_329)
            for name in ("small-1", "big")
        ),
        unfilled=(TaskPlace(REFUSED, 0), TaskPlace(REFUSED, 1)),
        render_failed=(SIMPLEST_PLACES[1],),
    )


def test_the_text_is_a_table_per_subject_then_the_tasks_left_out() -> None:
    estimate = DryRun(
        subjects=(
            _estimate("small-1", to_make=10, sent=66_245, largest=25_889),
            _estimate("big", done=2),
        ),
        unfilled=(TaskPlace(REFUSED, 0),),
        render_failed=(SIMPLEST_PLACES[1],),
    )

    assert dry_run_text(estimate) == (
        "What a run would call, per Subject (sizes in UTF-8 bytes)\n"
        "Subject  units done  calls recorded  calls to make  bytes to send"
        "  largest request    limit\n"
        "small-1           0               0             10         66,245"
        "           25,889  400,000\n"
        "big               2               0              0              0"
        "                -  400,000\n"
        "Tasks left out, with why\n"
        # The two cells' names are of one length, a level and a version
        # count apiece.
        f"{'Task':<{len(REFUSED_NAME) + 2}}  why\n"
        f"{REFUSED_NAME}/0  unfilled\n"
        f"{SIMPLEST_NAME}/1  render_failed\n"
    )


def test_the_text_says_when_no_task_is_left_out() -> None:
    estimate = DryRun(subjects=(), unfilled=(), render_failed=())

    assert dry_run_text(estimate).endswith("Tasks left out: none\n")
