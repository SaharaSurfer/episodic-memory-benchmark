from collections.abc import Callable
from dataclasses import replace
from typing import Any, cast

import pytest

from mbench.challenge.construction import (
    Challenge,
    EvaluationKey,
    NoCandidateLeft,
    construct_challenge,
)
from mbench.challenge.spec import ChallengeSpec
from mbench.config import BenchmarkConfig
from mbench.core.records.log import Log
from mbench.packs.spec import LoadedPack
from mbench.saved_task import (
    Agreement,
    Comparison,
    Rebuild,
    RebuildWay,
    SavedTask,
    UnfilledSavedTask,
    document,
)
from mbench.startup import COMMITTED_CONFIG, Benchmark, load_benchmark
from mbench.task import (
    TaskPlace,
    task_on,
    task_parameters,
)
from mbench.task_builder import (
    ChallengeConstruction,
    Task,
    TaskBuilder,
    UnfilledTask,
)
from mbench.written_form import written_form
from tests.batches import (
    REFUSED,
    SIMPLEST,
)
from tests.benchmark_config import LEVEL

BATCH_SEED = 7


@pytest.fixture(scope="module")
def benchmark() -> Benchmark:
    """The committed benchmark, on the finance pack."""

    return load_benchmark(COMMITTED_CONFIG)


@pytest.fixture(scope="module")
def task(benchmark: Benchmark) -> Task:
    """The simplest cell's task of index 1 in the batch."""

    return _built(
        TaskBuilder().build(benchmark, task_parameters(BATCH_SEED, SIMPLEST, 1))
    )


def _built(outcome: Task | UnfilledTask) -> Task:
    """The task, which the test needs filled."""

    assert isinstance(outcome, Task)

    return outcome


def _filled(saved: SavedTask | UnfilledSavedTask) -> SavedTask:
    """The saved task, which the test needs filled."""

    assert isinstance(saved, SavedTask)

    return saved


def test_a_tasks_document_holds_its_metadata_target_spec_and_key(
    task: Task,
) -> None:
    saved = _filled(document(BATCH_SEED, TaskPlace(SIMPLEST, 1), task))
    written = cast(dict[str, Any], written_form(saved))

    assert saved.target_spec == task.challenge.target_spec
    assert saved.evaluation_key == task.challenge.evaluation_key

    assert list(written) == ["metadata", "target_spec", "evaluation_key"]
    assert written["metadata"] == {
        "cell": {
            "num_sessions": LEVEL,
            "versions": 1,
            "mode": "latest",
            "lures": 0,
            "status": "answerable",
            "hops": 0,
        },
        "index": 1,
        "batch_seed": 7,
        "task_seed": 15775953905259311380,
        "first_scenario_seed": 15451992100394144891,
        "ended_on_scenario_seed": 15451992100394144891,
        "backbone_draws": 1,
    }


def _refusing_the_first() -> ChallengeConstruction:
    """Construction finding no candidate on the first backbone it is given."""

    calls = 0

    def refusing_the_first(
        base: Log,
        pack: LoadedPack,
        config: BenchmarkConfig,
        spec: ChallengeSpec,
        task_seed: int,
    ) -> Challenge | NoCandidateLeft:
        """Construction, finding no candidate on the first backbone."""

        nonlocal calls
        calls += 1
        outcome = construct_challenge(base, pack, config, spec, task_seed)
        if calls == 1:
            return NoCandidateLeft(outcome.report)

        return outcome

    return refusing_the_first


@pytest.fixture(scope="module")
def redrawn(benchmark: Benchmark) -> SavedTask:
    """The simplest cell's task of index 0, its document after one redraw."""

    built = _built(
        TaskBuilder(construction=_refusing_the_first()).build(
            benchmark, task_parameters(BATCH_SEED, SIMPLEST, 0)
        )
    )

    return _filled(document(BATCH_SEED, TaskPlace(SIMPLEST, 0), built))


def _rebuilt(
    benchmark: Benchmark,
    rebuild: Rebuild,
    construction: ChallengeConstruction = construct_challenge,
) -> Task | UnfilledTask:
    """The task the rebuild gives."""

    return TaskBuilder(construction=construction).build(
        benchmark, rebuild.parameters, draws=rebuild.draws
    )


MATCHES = Comparison(Agreement.MATCHES)


def test_a_quick_rebuild_is_one_draw_on_the_seed_the_task_ended_on(
    benchmark: Benchmark, redrawn: SavedTask
) -> None:
    metadata = redrawn.metadata
    assert metadata.ended_on_scenario_seed is not None
    rebuild = metadata.quick_rebuild

    assert metadata.backbone_draws == 2
    assert metadata.ended_on_scenario_seed != metadata.first_scenario_seed
    assert rebuild == Rebuild(
        RebuildWay.QUICK,
        task_on(SIMPLEST, metadata.ended_on_scenario_seed, metadata.task_seed),
        1,
    )
    assert redrawn.compare(rebuild, _rebuilt(benchmark, rebuild)) == MATCHES


def test_a_full_rebuild_of_a_redrawn_task_matches_with_its_redraws(
    benchmark: Benchmark, redrawn: SavedTask
) -> None:
    metadata = redrawn.metadata
    rebuild = metadata.full_rebuild

    rebuilt = _rebuilt(benchmark, rebuild, _refusing_the_first())

    assert rebuild == Rebuild(
        RebuildWay.FULL,
        task_on(SIMPLEST, metadata.first_scenario_seed, metadata.task_seed),
        2,
    )
    assert redrawn.compare(rebuild, rebuilt) == MATCHES


def test_a_full_rebuild_ending_on_another_backbone_names_the_metadata(
    benchmark: Benchmark, redrawn: SavedTask
) -> None:
    rebuild = redrawn.metadata.full_rebuild

    # The first backbone takes the task now, so no redraw is needed.
    rebuilt = _rebuilt(benchmark, rebuild)

    # Another backbone gives another challenge, so its fields differ too.
    assert redrawn.compare(rebuild, rebuilt) == Comparison(
        Agreement.DIFFERS,
        target_spec=("selector",),
        evaluation_key=(
            "gold",
            "gold_sessions",
            "oracle_sessions",
            "other_holders",
            "named",
        ),
        metadata=("ended_on_scenario_seed", "backbone_draws"),
    )


@pytest.mark.parametrize(
    ("field", "alter"),
    [
        ("gold", lambda key: replace(key, gold=None)),
        # A nested record is named as the key's field that holds it.
        (
            "covariates",
            lambda key: replace(
                key,
                covariates=replace(
                    key.covariates,
                    hop_filter_reads=not key.covariates.hop_filter_reads,
                ),
            ),
        ),
    ],
)
def test_a_rebuild_differing_in_a_key_field_names_it(
    task: Task,
    field: str,
    alter: Callable[[EvaluationKey], EvaluationKey],
) -> None:
    saved = _filled(document(BATCH_SEED, TaskPlace(SIMPLEST, 1), task))
    built = task.challenge
    rekeyed = replace(
        task,
        challenge=replace(built, evaluation_key=alter(built.evaluation_key)),
    )

    assert saved.compare(saved.metadata.quick_rebuild, rekeyed) == Comparison(
        Agreement.DIFFERS, evaluation_key=(field,)
    )


def test_a_saved_task_whose_rebuild_is_unfilled_no_longer_builds(
    task: Task,
) -> None:
    saved = _filled(document(BATCH_SEED, TaskPlace(SIMPLEST, 1), task))
    rebuild = saved.metadata.quick_rebuild

    unfilled = UnfilledTask(rebuild.parameters, ())

    assert saved.compare(rebuild, unfilled) == Comparison(
        Agreement.NO_LONGER_BUILDS
    )


def _unfilled_saved(unfilled: UnfilledTask) -> UnfilledSavedTask:
    """The unfilled task's document."""

    saved = document(BATCH_SEED, TaskPlace(SIMPLEST, 1), unfilled)
    assert isinstance(saved, UnfilledSavedTask), saved

    return saved


def test_a_saved_unfilled_task_whose_full_rebuild_builds_now_builds(
    unfilled: UnfilledTask, task: Task
) -> None:
    saved = _unfilled_saved(unfilled)

    assert saved.compare(saved.metadata.full_rebuild, task) == Comparison(
        Agreement.NOW_BUILDS
    )


def test_a_saved_unfilled_task_still_unfilled_matches(
    unfilled: UnfilledTask,
) -> None:
    saved = _unfilled_saved(unfilled)
    rebuild = saved.metadata.full_rebuild

    assert rebuild.draws == 5
    assert saved.compare(rebuild, unfilled) == MATCHES


def test_an_unfilled_task_has_no_quick_rebuild(
    unfilled: UnfilledTask,
) -> None:
    saved = _unfilled_saved(unfilled)

    with pytest.raises(ValueError, match="no backbone took the task"):
        _ = saved.metadata.quick_rebuild


def _no_candidate(
    base: Log,
    pack: LoadedPack,
    config: BenchmarkConfig,
    spec: ChallengeSpec,
    task_seed: int,
) -> NoCandidateLeft:
    """Construction, finding no candidate on any backbone."""

    outcome = construct_challenge(base, pack, config, spec, task_seed)

    return NoCandidateLeft(outcome.report)


@pytest.fixture(scope="module")
def unfilled(benchmark: Benchmark) -> UnfilledTask:
    """The simplest cell's task of index 1, which no backbone could take."""

    outcome = TaskBuilder(construction=_no_candidate).build(
        benchmark, task_parameters(BATCH_SEED, SIMPLEST, 1)
    )
    assert isinstance(outcome, UnfilledTask)

    return outcome


def test_an_unfilled_tasks_document_holds_its_metadata_only(
    unfilled: UnfilledTask,
) -> None:
    saved = _unfilled_saved(unfilled)

    assert list(cast(dict[str, Any], written_form(saved))) == ["metadata"]


def test_an_unfilled_task_ended_on_no_seed_and_drew_the_cap(
    unfilled: UnfilledTask,
) -> None:
    metadata = cast(
        dict[str, Any], written_form(_unfilled_saved(unfilled).metadata)
    )

    # The committed config's cap is 5 draws.
    assert {
        name: metadata[name]
        for name in (
            "task_seed",
            "first_scenario_seed",
            "ended_on_scenario_seed",
            "backbone_draws",
        )
    } == {
        "task_seed": 15775953905259311380,
        "first_scenario_seed": 15451992100394144891,
        "ended_on_scenario_seed": None,
        "backbone_draws": 5,
    }


def test_a_document_of_a_task_at_another_cells_place_is_refused(
    task: Task,
) -> None:
    with pytest.raises(ValueError, match="another cell"):
        document(BATCH_SEED, TaskPlace(REFUSED, 1), task)
