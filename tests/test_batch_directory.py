import datetime
import json
import os
import re
import shutil
from collections.abc import Callable, Sequence
from dataclasses import fields, is_dataclass, replace
from decimal import Decimal
from enum import Enum, StrEnum, auto
from pathlib import Path
from typing import Any, cast, get_args, get_type_hints

import pytest

from mbench.batch_directory import (
    _REASONS,
    ListedTask,
    Pass,
    SavedTaskError,
    compare,
    is_done,
    is_render_failed,
    list_batch,
    mark_done,
    metadata,
    not_done,
    read_dialogue_twin,
    read_evaluation_key,
    read_graph_twin,
    read_question,
    read_regeneration_log,
    read_task,
    remove_later,
    remove_temporary_files,
    write_render,
    write_task,
)
from mbench.build_pass import write_batch
from mbench.challenge.construction import (
    AskedRelation,
    Challenge,
    DecoyFailure,
    Hop,
    NoCandidateLeft,
    PlacementRefusal,
    Provenance,
    TargetSpec,
    construct_challenge,
)
from mbench.challenge.cue import CueForm
from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.config import BenchmarkConfig
from mbench.core.records.log import Log
from mbench.core.regeneration_log import (
    Level,
    Outcome,
    RegenerationRecord,
    Retry,
    Stage,
)
from mbench.core.values.calendar_date import CalendarDate
from mbench.packs.finance.values import MonetaryAmount
from mbench.packs.finance.world import (
    EFFECTIVE_DATE,
    IS_ABOUT,
    SERVICE_CASE,
    TRANSACTION,
)
from mbench.packs.spec import Direction, LoadedPack
from mbench.questions.formulation import FormulatedQuestion
from mbench.rendering.checks import RenderingFailure
from mbench.rendering.dialogue_twin import dialogue_lines
from mbench.saved_task import (
    Agreement,
    Comparison,
    Rebuild,
    SavedTask,
    UnfilledSavedTask,
)
from mbench.session_texts import SessionTexts
from mbench.startup import COMMITTED_CONFIG, Benchmark, load_benchmark
from mbench.task import (
    BatchParameters,
    TaskPlace,
    task_parameters,
)
from mbench.task_builder import (
    ChallengeConstruction,
    RedrawReason,
    Task,
    TaskBuilder,
    UnfilledTask,
    build_batch,
    regeneration_records,
)
from tests.batches import (
    ABSENT,
    CONFLICTING,
    DATED_HOP_LURES,
    REFUSED,
    SIMPLEST,
    refusing_one_cell,
    write_mixed_batch,
)
from tests.directory import files, holding, write_files
from tests.rendering.graph_twin_parser import assert_round_trips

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


def test_a_task_is_saved_under_its_cells_levels_and_its_index(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    write_task(
        benchmark, tmp_path, BATCH_SEED, TaskPlace(SIMPLEST, 1), task, ()
    )

    assert (
        tmp_path / "tasks" / "8-1-latest-0-answerable-0" / "1" / "task.json"
    ).is_file()


def test_a_saved_task_reads_back_equal(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    write_task(
        benchmark, tmp_path, BATCH_SEED, TaskPlace(SIMPLEST, 1), task, ()
    )

    saved = _filled(read_task(benchmark, tmp_path, TaskPlace(SIMPLEST, 1)))

    assert saved.metadata.full_rebuild.parameters == task.parameters
    assert saved.target_spec == task.challenge.target_spec
    assert saved.evaluation_key == task.challenge.evaluation_key
    assert saved.evaluation_key.gold == MonetaryAmount(Decimal("0.00"))


def test_a_saved_key_holds_the_asked_type_and_relation_by_name(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    path = write_task(
        benchmark, tmp_path, BATCH_SEED, TaskPlace(SIMPLEST, 1), task, ()
    )

    written = json.loads(path.read_text())["evaluation_key"]

    assert written["asked"] == {
        "type": "DEPOSIT_ACCOUNT",
        "relation": "hasMonthlyFee",
    }


def _rebuilt(
    benchmark: Benchmark,
    rebuild: Rebuild,
    construction: ChallengeConstruction = construct_challenge,
) -> Task | UnfilledTask:
    """The task the rebuild gives."""

    return TaskBuilder(construction=construction).build(
        benchmark, rebuild.parameters, draws=rebuild.draws
    )


def test_a_task_written_twice_gives_the_same_bytes(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    first = write_task(
        benchmark,
        tmp_path / "first",
        BATCH_SEED,
        TaskPlace(SIMPLEST, 1),
        task,
        (),
    ).read_bytes()
    second = write_task(
        benchmark,
        tmp_path / "second",
        BATCH_SEED,
        TaskPlace(SIMPLEST, 1),
        task,
        (),
    ).read_bytes()

    assert first == second
    # Its graph twin, its question and its marker too.
    assert files(tmp_path / "first") == files(tmp_path / "second")
    assert first.endswith(b"}\n")
    assert str(tmp_path).encode() not in first


def test_a_writer_failing_part_way_leaves_no_task_file(
    benchmark: Benchmark,
    task: Task,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def half_then_fail(path: Path, data: str, **_: object) -> int:
        """Write half the text, as a full disk would, then fail."""

        with path.open("w") as file:
            file.write(data[: len(data) // 2])
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", half_then_fail)

    with pytest.raises(OSError, match="disk full"):
        write_task(
            benchmark, tmp_path, BATCH_SEED, TaskPlace(SIMPLEST, 1), task, ()
        )

    assert list(tmp_path.rglob("task.json")) == []


# The plainest dated cell, whose task of index 31 is the batch's first
# with a coarse cue: the finance pack's months rarely hold one session.
DATED = replace(SIMPLEST, spec=replace(SIMPLEST.spec, mode=Mode.DATED))

# A task of each cue form the finance pack gives, by its cell and index.
#
# Every field of the target spec and the key is filled in one of them, or in
# a conflicting or an absent task:
# - event_own (DATED_HOP_LURES, 6): the selector's path, the cue's own
#   event, the lookalikes with their recipes and ends, the appearances,
#   the lure values, the other versions, the other holders of either
#   origin, the hop filter covariate, the named entity, hops.
# - event_other (DATED_HOP_LURES, 3): a cue event's entity, relation and
#   status value.
# - exact (DATED_HOP_LURES, 2): the cue fallbacks.
# - coarse (DATED, 31): the coarse form.
# - a conflicting task (CONFLICTING): a gold set; an absent task (ABSENT):
#   the absence, its edit and its lure relations.
CUE_FORMS = {
    CueForm.EVENT_OWN: (DATED_HOP_LURES, 6),
    CueForm.EVENT_OTHER: (DATED_HOP_LURES, 3),
    CueForm.EXACT: (DATED_HOP_LURES, 2),
    CueForm.COARSE: (DATED, 31),
}


@pytest.fixture(scope="module")
def dated(benchmark: Benchmark) -> dict[CueForm, Task]:
    """A task of each cue form, built once for the module."""

    return {
        form: _built(
            TaskBuilder().build(
                benchmark, task_parameters(BATCH_SEED, cell, index)
            )
        )
        for form, (cell, index) in CUE_FORMS.items()
    }


def _written(
    benchmark: Benchmark, dated: dict[CueForm, Task], form: CueForm, batch: Path
) -> Path:
    """The file the task of the cue form is written to in the batch."""

    return write_task(
        benchmark,
        batch,
        BATCH_SEED,
        TaskPlace(*CUE_FORMS[form]),
        dated[form],
        (),
    )


def _read(benchmark: Benchmark, form: CueForm, batch: Path) -> SavedTask:
    """The task of the cue form, as read back from the batch."""

    return _filled(read_task(benchmark, batch, TaskPlace(*CUE_FORMS[form])))


@pytest.mark.parametrize("form", CueForm)
def test_a_dated_task_reads_back_equal_with_each_cue_form(
    benchmark: Benchmark,
    dated: dict[CueForm, Task],
    form: CueForm,
    tmp_path: Path,
) -> None:
    challenge = dated[form].challenge
    _written(benchmark, dated, form, tmp_path)

    saved = _read(benchmark, form, tmp_path)

    assert challenge.target_spec.cue is not None
    assert challenge.target_spec.cue.form is form
    assert saved.target_spec == challenge.target_spec
    assert saved.evaluation_key == challenge.evaluation_key
    assert saved.target_spec.cue is not None
    assert type(saved.target_spec.cue.date) is datetime.date


def test_every_field_is_filled_by_a_dated_task_or_another_status(
    dated: dict[CueForm, Task], conflicting: Task, absent: Task
) -> None:
    def filled(value: object) -> bool:
        """Whether the field holds something to write."""

        return value is not None and value != () and value != {}

    def unfilled(objects: Sequence[object]) -> set[str]:
        """The fields no one of the objects fills."""

        return {
            field.name
            for field in fields(cast(Any, objects[0]))
            if not any(filled(getattr(each, field.name)) for each in objects)
        }

    tasks = [*dated.values(), conflicting, absent]
    specs = [task.challenge.target_spec for task in tasks]
    keys = [task.challenge.evaluation_key for task in tasks]
    absences = [key.absence for key in keys if key.absence]
    cues = [spec.cue for spec in specs if spec.cue]
    events = [cue.event for cue in cues if cue.event]
    holders = [each for key in keys for each in key.other_holders]
    kinds: dict[str, Sequence[object]] = {
        "target spec": specs,
        "selector": [spec.selector for spec in specs],
        "hop": [hop for spec in specs for hop in spec.selector.path],
        "cue": cues,
        "cue event": events,
        "cue fallback": [each for key in keys for each in key.cue_fallbacks],
        "lookalike": [each for key in keys for each in key.lookalikes],
        "other holder": holders,
        "version": [
            *(each for key in keys for each in key.other_versions),
            *(each for holder in holders for each in holder.versions),
        ],
        "covariates": [key.covariates for key in keys],
        "absence": absences,
        "edit": [each.edit for each in absences],
        "lure relation": [
            each for absence in absences for each in absence.lure_relations
        ],
    }

    assert {kind: unfilled(objects) for kind, objects in kinds.items()} == {
        kind: set() for kind in kinds
    }
    assert unfilled(keys) == set()
    # Every shape gold takes: a value, a set of values, and none.
    golds = {type(key.gold) for key in keys}
    assert {frozenset, type(None), MonetaryAmount} <= golds
    # Every origin a holder or a version can have.
    assert {holder.origin for holder in holders} == set(Provenance)


def test_a_saved_key_holds_evidences_two_parts_and_not_their_union(
    benchmark: Benchmark, dated: dict[CueForm, Task], tmp_path: Path
) -> None:
    # Asked through a hop, so both parts are filled.
    key = dated[CueForm.EVENT_OWN].challenge.evaluation_key
    path = _written(benchmark, dated, CueForm.EVENT_OWN, tmp_path)

    written = json.loads(path.read_text())["evaluation_key"]
    saved = _read(benchmark, CueForm.EVENT_OWN, tmp_path)

    assert key.gold_sessions != ()
    assert key.link_session is not None
    assert written["gold_sessions"] == list(key.gold_sessions)
    assert written["link_session"] == key.link_session
    assert "evidence" not in written
    assert saved.evaluation_key == key


def test_a_backward_hop_reads_back_backward(
    benchmark: Benchmark, dated: dict[CueForm, Task], tmp_path: Path
) -> None:
    # The finance pack's hops walk their links forward, so the backward
    # direction is written into the file by hand.
    path = _written(benchmark, dated, CueForm.EVENT_OWN, tmp_path)
    document = json.loads(path.read_text())
    hop = document["target_spec"]["selector"]["path"][0]
    assert hop["direction"] == "forward"
    hop["direction"] = "backward"
    path.write_text(json.dumps(document))

    saved = _read(benchmark, CueForm.EVENT_OWN, tmp_path)

    assert saved.target_spec.selector.path[0].direction is Direction.BACKWARD


def test_a_hop_is_written_with_its_end_type_by_name(
    benchmark: Benchmark, dated: dict[CueForm, Task], tmp_path: Path
) -> None:
    path = _written(benchmark, dated, CueForm.EVENT_OWN, tmp_path)

    written = json.loads(path.read_text())["target_spec"]["selector"]["path"]

    # The task's own round trip reads the field back equal.
    assert written == [
        {
            "link": "hasCorrespondingAccount",
            "direction": "forward",
            "end_type": "CARD_ACCOUNT",
        }
    ]


@pytest.fixture(scope="module")
def conflicting(benchmark: Benchmark) -> Task:
    """A conflicting task, built once for the module."""

    return _built(
        TaskBuilder().build(
            benchmark, task_parameters(BATCH_SEED, *CONFLICTING)
        )
    )


@pytest.fixture(scope="module")
def absent(benchmark: Benchmark) -> Task:
    """An absent task, built once for the module."""

    return _built(
        TaskBuilder().build(benchmark, task_parameters(BATCH_SEED, *ABSENT))
    )


def test_a_conflicting_task_reads_back_equal_and_its_gold_is_a_set(
    benchmark: Benchmark, conflicting: Task, tmp_path: Path
) -> None:
    key = conflicting.challenge.evaluation_key
    write_task(
        benchmark,
        tmp_path,
        BATCH_SEED,
        TaskPlace(*CONFLICTING),
        conflicting,
        (),
    )

    saved = _filled(read_task(benchmark, tmp_path, TaskPlace(*CONFLICTING)))

    assert saved.target_spec == conflicting.challenge.target_spec
    assert saved.evaluation_key == key
    assert type(saved.evaluation_key.gold) is frozenset


def test_an_absent_task_reads_back_equal(
    benchmark: Benchmark, absent: Task, tmp_path: Path
) -> None:
    challenge = absent.challenge
    path = write_task(
        benchmark, tmp_path, BATCH_SEED, TaskPlace(*ABSENT), absent, ()
    )

    key = json.loads(path.read_text())["evaluation_key"]
    saved = _filled(read_task(benchmark, tmp_path, TaskPlace(*ABSENT)))

    assert key["gold"] is None
    assert key["named"] is None
    assert key["absence"] == {
        "source_lure": "wnerc",
        "edit": {
            "part": "lastFour",
            "value": {"class": "last_four", "payload": "0000"},
        },
        "lure_relations": [
            {"lure": "prsub", "relation": "far"},
            {"lure": "td8bz", "relation": "far"},
        ],
    }
    assert saved.target_spec == challenge.target_spec
    assert saved.evaluation_key == challenge.evaluation_key


def test_an_absent_tasks_target_spec_has_an_answerable_ones_shape(
    benchmark: Benchmark,
    absent: Task,
    dated: dict[CueForm, Task],
    tmp_path: Path,
) -> None:
    def filled(form: object, at: str = "") -> set[str]:
        """The paths of the form's fields that hold something, nested."""

        if isinstance(form, list):
            return {path for item in form for path in filled(item, f"{at}[]")}
        if not isinstance(form, dict):
            return set()
        return {
            path
            for key, item in form.items()
            if item not in (None, [])
            for path in {f"{at}.{key}", *filled(item, f"{at}.{key}")}
        }

    # The answerable task of the same cell and cue form.
    form = CueForm.EVENT_OTHER
    assert dated[form].parameters.cell == replace(
        ABSENT[0], spec=replace(ABSENT[0].spec, status=Status.ANSWERABLE)
    )
    assert absent.challenge.target_spec.cue is not None
    assert absent.challenge.target_spec.cue.form is form
    absent_path = write_task(
        benchmark, tmp_path, BATCH_SEED, TaskPlace(*ABSENT), absent, ()
    )
    answerable_path = _written(benchmark, dated, form, tmp_path)

    absent_spec = json.loads(absent_path.read_text())["target_spec"]
    answerable_spec = json.loads(answerable_path.read_text())["target_spec"]

    # Its anchor, relation, hop and cue are filled as an answerable task's.
    shape = {
        ".selector",
        ".selector.anchor",
        ".selector.anchor.type",
        ".selector.anchor.values",
        ".selector.anchor.values[][].class",
        ".selector.anchor.values[][].payload",
        ".selector.relation",
        ".selector.path",
        ".selector.path[].link",
        ".selector.path[].direction",
        ".selector.path[].end_type",
        ".cue",
        ".cue.form",
        ".cue.date",
        ".cue.event",
        ".cue.event.entity",
        ".cue.event.entity.type",
        ".cue.event.entity.values",
        ".cue.event.entity.values[][].class",
        ".cue.event.entity.values[][].payload",
    }
    assert filled(absent_spec) == shape
    # Only the answerable task's cue event names a status value, which an
    # event of another entity may or may not.
    assert filled(answerable_spec) == shape | {
        ".cue.event.relation",
        ".cue.event.value",
        ".cue.event.value.class",
        ".cue.event.value.payload",
    }


def _rewritten(path: Path, change: Callable[[dict[str, Any]], None]) -> None:
    """Rewrite the saved task's file with the change made to its JSON."""

    document = json.loads(path.read_text())
    change(document)
    path.write_text(json.dumps(document))


def _refused(benchmark: Benchmark, batch: Path, *names: str) -> None:
    """Reading the simplest cell's task of index 1 is refused, naming all."""

    with pytest.raises(SavedTaskError) as refusal:
        read_task(benchmark, batch, TaskPlace(SIMPLEST, 1))

    for name in names:
        assert name in str(refusal.value)


def test_a_file_that_is_not_json_is_refused_by_name(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    path = write_task(
        benchmark, tmp_path, BATCH_SEED, TaskPlace(SIMPLEST, 1), task, ()
    )
    path.write_text(path.read_text()[:-20])

    _refused(benchmark, tmp_path, f"{path}: not JSON")


def test_a_file_that_is_not_text_is_refused_by_name(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    path = write_task(
        benchmark, tmp_path, BATCH_SEED, TaskPlace(SIMPLEST, 1), task, ()
    )
    path.write_bytes(b"\xff\xfe{}")

    _refused(benchmark, tmp_path, f"{path}: not JSON")


def test_a_missing_task_file_is_refused_by_its_path(
    benchmark: Benchmark, tmp_path: Path
) -> None:
    path = tmp_path / "tasks" / "8-1-latest-0-answerable-0" / "1" / "task.json"

    _refused(benchmark, tmp_path, f"{path}: No such file or directory")


# Objects of the simplest task's file, by the name its errors give them:
# the top level, the metadata and an object nested in the key. Each with
# where it sits and a field it holds.
OBJECTS: dict[str, tuple[Callable[[dict[str, Any]], dict[str, Any]], str]] = {
    "": (lambda document: document, "metadata"),
    "metadata.": (lambda document: document["metadata"], "task_seed"),
    "evaluation_key.other_holders[0].versions[0].": (
        lambda document: (
            document["evaluation_key"]["other_holders"][0]["versions"][0]
        ),
        "origin",
    ),
}


@pytest.mark.parametrize("at", OBJECTS)
def test_a_missing_field_is_refused_by_file_and_field(
    benchmark: Benchmark, task: Task, tmp_path: Path, at: str
) -> None:
    sits, held = OBJECTS[at]
    path = write_task(
        benchmark, tmp_path, BATCH_SEED, TaskPlace(SIMPLEST, 1), task, ()
    )
    _rewritten(path, lambda document: sits(document).pop(held))

    _refused(benchmark, tmp_path, f"{path}: {at}{held} is missing")


@pytest.mark.parametrize("dropped", ["target_spec", "evaluation_key"])
def test_a_task_holding_only_one_of_spec_and_key_is_refused(
    benchmark: Benchmark, task: Task, tmp_path: Path, dropped: str
) -> None:
    # Only both absent marks an unfilled task.
    path = write_task(
        benchmark, tmp_path, BATCH_SEED, TaskPlace(SIMPLEST, 1), task, ()
    )
    _rewritten(path, lambda document: document.pop(dropped))

    _refused(benchmark, tmp_path, f"{path}: {dropped} is missing")


def test_a_file_whose_top_level_is_no_object_is_refused_by_name(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    path = write_task(
        benchmark, tmp_path, BATCH_SEED, TaskPlace(SIMPLEST, 1), task, ()
    )
    path.write_text("[]")

    _refused(benchmark, tmp_path, f"{path}: needs an object, not []")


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


def test_an_unfilled_task_reads_back_unfilled(
    benchmark: Benchmark, unfilled: UnfilledTask, tmp_path: Path
) -> None:
    write_task(
        benchmark, tmp_path, BATCH_SEED, TaskPlace(SIMPLEST, 1), unfilled, ()
    )

    saved = read_task(benchmark, tmp_path, TaskPlace(SIMPLEST, 1))

    assert isinstance(saved, UnfilledSavedTask)
    assert saved.metadata.full_rebuild.parameters == unfilled.parameters
    assert saved.metadata.ended_on_scenario_seed is None
    assert [field.name for field in fields(saved)] == ["metadata"]


@pytest.mark.parametrize("seed", [None, "3"])
def test_a_filled_task_ended_on_no_seed_is_refused(
    benchmark: Benchmark, task: Task, tmp_path: Path, seed: str | None
) -> None:
    path = write_task(
        benchmark, tmp_path, BATCH_SEED, TaskPlace(SIMPLEST, 1), task, ()
    )
    _rewritten(
        path,
        lambda document: document["metadata"].update(
            ended_on_scenario_seed=seed
        ),
    )

    _refused(
        benchmark,
        tmp_path,
        f"{path}: metadata.ended_on_scenario_seed needs an int: {seed!r}",
    )


def test_an_unfilled_task_ended_on_a_seed_is_refused(
    benchmark: Benchmark, unfilled: UnfilledTask, tmp_path: Path
) -> None:
    path = write_task(
        benchmark, tmp_path, BATCH_SEED, TaskPlace(SIMPLEST, 1), unfilled, ()
    )
    _rewritten(
        path,
        lambda document: document["metadata"].update(ended_on_scenario_seed=3),
    )

    _refused(
        benchmark,
        tmp_path,
        f"{path}: metadata.ended_on_scenario_seed needs null",
    )


@pytest.fixture(scope="module")
def batch(
    benchmark: Benchmark, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """A written batch of a filled cell and an unfilled one, two tasks each."""

    out = tmp_path_factory.mktemp("batch") / "out"
    write_mixed_batch(benchmark, out, BATCH_SEED)

    return out


def test_a_written_batch_reads_back_equal_to_one_built_in_memory(
    benchmark: Benchmark, batch: Path
) -> None:
    built, _ = build_batch(
        benchmark,
        BatchParameters(BATCH_SEED, (SIMPLEST, REFUSED), 2),
        builder=TaskBuilder(construction=refusing_one_cell),
    )
    places = [
        TaskPlace(SIMPLEST, 0),
        TaskPlace(SIMPLEST, 1),
        TaskPlace(REFUSED, 0),
        TaskPlace(REFUSED, 1),
    ]

    assert [isinstance(task, Task) for task in built] == [
        True,
        True,
        False,
        False,
    ]
    for place, task in zip(places, built, strict=True):
        saved = read_task(benchmark, batch, place)
        assert saved.metadata.full_rebuild.parameters == task.parameters
        if isinstance(task, Task):
            assert isinstance(saved, SavedTask)
            assert saved.target_spec == task.challenge.target_spec
            assert saved.evaluation_key == task.challenge.evaluation_key
        else:
            assert isinstance(saved, UnfilledSavedTask)


def test_a_batch_file_holds_its_seed_cells_and_tasks_per_cell(
    batch: Path,
) -> None:
    def levels(versions: int) -> dict[str, object]:
        """A cell of the batch as written, by its levels."""

        return {
            "num_sessions": 8,
            "versions": versions,
            "mode": "latest",
            "lures": 0,
            "status": "answerable",
            "hops": 0,
        }

    document = json.loads((batch / "batch.json").read_text())

    assert document == {
        "batch_seed": 7,
        "cells": [levels(1), levels(2)],
        "tasks_per_cell": 2,
    }


def test_a_listing_gives_every_task_and_says_the_batch_is_complete(
    benchmark: Benchmark, batch: Path
) -> None:
    listing = list_batch(benchmark, batch)

    assert listing.complete
    assert listing.parameters.batch_seed == 7
    assert listing.tasks == (
        ListedTask(TaskPlace(SIMPLEST, 0), filled=True),
        ListedTask(TaskPlace(SIMPLEST, 1), filled=True),
        ListedTask(TaskPlace(REFUSED, 0), filled=False),
        ListedTask(TaskPlace(REFUSED, 1), filled=False),
    )


def test_a_partial_batch_lists_the_tasks_present_as_incomplete(
    benchmark: Benchmark, batch: Path, tmp_path: Path
) -> None:
    copy = tmp_path / "batch"
    shutil.copytree(batch, copy)
    (copy / "batch.json").rename(copy / "batch.partial.json")
    shutil.rmtree(copy / "tasks" / "8-1-latest-0-answerable-0")

    listing = list_batch(benchmark, copy)

    assert not listing.complete
    assert listing.tasks == (
        ListedTask(TaskPlace(REFUSED, 0), filled=False),
        ListedTask(TaskPlace(REFUSED, 1), filled=False),
    )


def test_a_complete_batch_missing_a_task_is_refused_naming_it(
    benchmark: Benchmark, batch: Path, tmp_path: Path
) -> None:
    copy = tmp_path / "batch"
    shutil.copytree(batch, copy)
    shutil.rmtree(copy / "tasks" / "8-2-latest-0-answerable-0")

    with pytest.raises(
        SavedTaskError,
        match=r"8-2-latest-0-answerable-0/0/task\.json: No such file",
    ):
        list_batch(benchmark, copy)


@pytest.mark.parametrize("marker", ["batch.json", "batch.partial.json"])
def test_a_batch_file_with_an_unknown_field_is_refused_by_name(
    benchmark: Benchmark, tmp_path: Path, marker: str
) -> None:
    (tmp_path / marker).write_text(
        '{"batch_seed": 7, "cells": [], "tasks_per_cell": 1, "colour": 1}'
    )

    with pytest.raises(
        SavedTaskError, match=rf"{marker}: colour is not a field"
    ):
        list_batch(benchmark, tmp_path)


@pytest.mark.parametrize("contents", [[], ["notes.txt"], ["tasks/"]])
def test_a_path_that_is_no_batch_is_refused_when_listed(
    benchmark: Benchmark, tmp_path: Path, contents: list[str]
) -> None:
    for name in contents:
        holding(tmp_path, name)

    with pytest.raises(SavedTaskError, match=f"{tmp_path}: no batch here"):
        list_batch(benchmark, tmp_path)


def test_a_file_named_as_the_batch_is_refused_when_listed(
    benchmark: Benchmark, tmp_path: Path
) -> None:
    batch_file = tmp_path / "batch.json"
    batch_file.write_text('{"batch_seed": 7, "cells": [], "tasks_per_cell": 1}')

    with pytest.raises(SavedTaskError, match=f"{batch_file}: no batch here"):
        list_batch(benchmark, batch_file)


def test_a_missing_path_is_refused_when_listed(
    benchmark: Benchmark, tmp_path: Path
) -> None:
    with pytest.raises(SavedTaskError, match="no batch here"):
        list_batch(benchmark, tmp_path / "nowhere")


def test_a_batch_written_twice_gives_the_same_bytes(
    benchmark: Benchmark, batch: Path, tmp_path: Path
) -> None:
    again = tmp_path / "again"
    write_mixed_batch(benchmark, again, BATCH_SEED)

    assert files(again) == files(batch)
    # Exactly these: a filled task's graph twin and question, neither for an
    # unfilled one, and no temporary file.
    assert sorted(files(batch)) == [
        "batch.json",
        "reports/8-1-latest-0-answerable-0/0.json",
        "reports/8-1-latest-0-answerable-0/1.json",
        "reports/8-2-latest-0-answerable-0/0.json",
        "reports/8-2-latest-0-answerable-0/1.json",
        "reports/regeneration_log.jsonl",
        "tasks/8-1-latest-0-answerable-0/0/.build.done",
        "tasks/8-1-latest-0-answerable-0/0/graph.jsonl",
        "tasks/8-1-latest-0-answerable-0/0/question.json",
        "tasks/8-1-latest-0-answerable-0/0/task.json",
        "tasks/8-1-latest-0-answerable-0/1/.build.done",
        "tasks/8-1-latest-0-answerable-0/1/graph.jsonl",
        "tasks/8-1-latest-0-answerable-0/1/question.json",
        "tasks/8-1-latest-0-answerable-0/1/task.json",
        "tasks/8-2-latest-0-answerable-0/0/.build.done",
        "tasks/8-2-latest-0-answerable-0/0/task.json",
        "tasks/8-2-latest-0-answerable-0/1/.build.done",
        "tasks/8-2-latest-0-answerable-0/1/task.json",
    ]
    assert files(batch)["tasks/8-1-latest-0-answerable-0/0/.build.done"] == b""


def test_a_built_tasks_graph_twin_parses_back_into_its_rebuilt_g_noisy(
    benchmark: Benchmark, batch: Path
) -> None:
    saved = _filled(read_task(benchmark, batch, TaskPlace(SIMPLEST, 1)))
    challenge = _built(
        _rebuilt(benchmark, saved.metadata.quick_rebuild)
    ).challenge
    dates = {
        index: cast(datetime.date, row.date)
        for index, row in challenge.merged_log.sessions.items()
    }
    graph = batch / "tasks" / "8-1-latest-0-answerable-0" / "1" / "graph.jsonl"

    text = graph.read_text(encoding="utf-8")
    # Split on newlines only, each kept, so a block holding another line
    # break is refused by the parser.
    lines = [f"{line}\n" for line in text.split("\n")[:-1]]

    assert text.endswith("\n")
    # A block per session, and nothing else: no format note.
    assert len(lines) == 8
    assert_round_trips(lines, challenge.g_noisy, benchmark.pack, dates)


def test_a_saved_task_is_read_and_listed_without_its_graph_twin(
    benchmark: Benchmark, batch: Path, tmp_path: Path
) -> None:
    copy = tmp_path / "batch"
    shutil.copytree(batch, copy)
    # A directory in its place, so any attempt to open it fails.
    for graph in copy.rglob("graph.jsonl"):
        graph.unlink()
        graph.mkdir()
    place = TaskPlace(SIMPLEST, 1)

    assert read_task(benchmark, copy, place) == read_task(
        benchmark, batch, place
    )
    assert list_batch(benchmark, copy) == list_batch(benchmark, batch)


def test_a_filled_task_has_its_question_beside_its_marker(
    batch: Path,
) -> None:
    filled = batch / "tasks" / "8-1-latest-0-answerable-0"
    unfilled = batch / "tasks" / "8-2-latest-0-answerable-0"

    assert json.loads((filled / "1" / "question.json").read_text()) == {
        "question": "What is the monthly fee on the checking account ending "
        "9552?",
        "asked": {"type": "DEPOSIT_ACCOUNT", "relation": "hasMonthlyFee"},
    }
    for index in ("0", "1"):
        assert (filled / index / "question.json").is_file()
        assert (filled / index / ".build.done").is_file()
        # Marked built, yet with no question to ask.
        assert not (unfilled / index / "question.json").exists()
        assert (unfilled / index / ".build.done").is_file()


def test_a_place_is_done_for_a_pass_once_marked_and_for_no_other(
    tmp_path: Path,
) -> None:
    place = TaskPlace(SIMPLEST, 1)
    before = {each: is_done(tmp_path, place, each) for each in Pass}

    mark_done(tmp_path, place, Pass.RENDER)

    assert before == {Pass.BUILD: False, Pass.RENDER: False}
    assert {each: is_done(tmp_path, place, each) for each in Pass} == {
        Pass.BUILD: False,
        Pass.RENDER: True,
    }
    assert files(tmp_path) == {
        "tasks/8-1-latest-0-answerable-0/1/.render.done": b""
    }


def test_the_render_passs_temporary_files_are_removed_with_the_others(
    tmp_path: Path,
) -> None:
    task = tmp_path / "tasks" / "8-1-latest-0-answerable-0" / "1"
    task.mkdir(parents=True)
    (task / ".render.done.tmp").write_text("")
    (task / "dialogue.jsonl.tmp").write_text("")
    reports = tmp_path / "reports" / "8-1-latest-0-answerable-0"
    reports.mkdir(parents=True)
    (reports / "1.render.json.tmp").write_text("")

    remove_temporary_files(tmp_path)

    assert files(tmp_path) == {}


def test_the_places_not_done_for_a_pass_are_those_unmarked_in_batch_order(
    tmp_path: Path,
) -> None:
    parameters = BatchParameters(BATCH_SEED, (SIMPLEST, REFUSED), 2)
    order = [place for place, _ in parameters.tasks()]
    first, second, third, fourth = order
    for place in (first, third):
        mark_done(tmp_path, place, Pass.BUILD)
    # Done for another pass is not done for this one.
    mark_done(tmp_path, second, Pass.RENDER)

    assert not_done(tmp_path, parameters, Pass.BUILD) == [second, fourth]
    assert not_done(tmp_path, parameters, Pass.RENDER) == [
        first,
        third,
        fourth,
    ]


def test_a_tasks_render_is_removed_and_nothing_else(tmp_path: Path) -> None:
    kept = {
        # The task's build files and its build marker.
        "tasks/8-1-latest-0-answerable-0/1/task.json": b"task",
        "tasks/8-1-latest-0-answerable-0/1/graph.jsonl": b"graph",
        "tasks/8-1-latest-0-answerable-0/1/question.json": b"question",
        "tasks/8-1-latest-0-answerable-0/1/.build.done": b"",
        "reports/8-1-latest-0-answerable-0/1.json": b"report",
        # Another task's render.
        "tasks/8-1-latest-0-answerable-0/0/dialogue.jsonl": b"dialogue",
        "tasks/8-1-latest-0-answerable-0/0/.render.done": b"",
        "reports/8-1-latest-0-answerable-0/0.render.json": b"render",
    }
    removed = {
        "tasks/8-1-latest-0-answerable-0/1/dialogue.jsonl": b"dialogue",
        "tasks/8-1-latest-0-answerable-0/1/.render.done": b"",
        "reports/8-1-latest-0-answerable-0/1.render.json": b"render",
    }
    write_files(tmp_path, {**kept, **removed})

    remove_later(tmp_path, TaskPlace(SIMPLEST, 1), Pass.BUILD)

    assert files(tmp_path) == kept


@pytest.mark.parametrize(
    "present",
    [
        "tasks/8-1-latest-0-answerable-0/1/dialogue.jsonl",
        "tasks/8-1-latest-0-answerable-0/1/.render.done",
        "reports/8-1-latest-0-answerable-0/1.render.json",
    ],
)
def test_a_tasks_render_is_removed_whichever_of_its_files_are_present(
    tmp_path: Path, present: str
) -> None:
    (tmp_path / present).parent.mkdir(parents=True)
    (tmp_path / present).write_text("")

    remove_later(tmp_path, TaskPlace(SIMPLEST, 1), Pass.BUILD)

    assert files(tmp_path) == {}


def test_removing_the_render_of_a_task_never_rendered_changes_nothing(
    tmp_path: Path,
) -> None:
    remove_later(tmp_path, TaskPlace(SIMPLEST, 1), Pass.BUILD)

    assert list(tmp_path.iterdir()) == []


def test_the_last_pass_has_nothing_after_it_to_remove(tmp_path: Path) -> None:
    rendered = {
        "tasks/8-1-latest-0-answerable-0/1/task.json": b"task",
        "tasks/8-1-latest-0-answerable-0/1/.build.done": b"",
        "tasks/8-1-latest-0-answerable-0/1/dialogue.jsonl": b"dialogue",
        "tasks/8-1-latest-0-answerable-0/1/.render.done": b"",
        "reports/8-1-latest-0-answerable-0/1.render.json": b"render",
    }
    write_files(tmp_path, rendered)

    remove_later(tmp_path, TaskPlace(SIMPLEST, 1), Pass.RENDER)

    assert files(tmp_path) == rendered


def test_the_passes_follow_their_declaration_each_after_the_one_before() -> (
    None
):
    assert [each.before for each in Pass] == [None, Pass.BUILD]


def test_a_render_is_removed_marker_first_then_in_the_reverse_of_its_writing(
    task: Task, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    place = TaskPlace(SIMPLEST, 1)
    written: list[str] = []
    removed: list[str] = []
    replace_file, unlink = os.replace, Path.unlink

    def replacing(source: Path, target: Path) -> None:
        """Replace as the module does, keeping the file written."""

        written.append(str(Path(target).relative_to(tmp_path)))
        replace_file(source, target)

    def unlinking(path: Path, missing_ok: bool = False) -> None:
        """Unlink as the path does, keeping the file removed."""

        removed.append(str(path.relative_to(tmp_path)))
        unlink(path, missing_ok=missing_ok)

    with monkeypatch.context() as patched:
        patched.setattr(os, "replace", replacing)
        write_render(tmp_path, place, task.parameters, ["m"], (), ["line\n"])
        mark_done(tmp_path, place, Pass.RENDER)
        patched.setattr(Path, "unlink", unlinking)
        remove_later(tmp_path, place, Pass.BUILD)

    assert written == [
        "reports/8-1-latest-0-answerable-0/1.render.json",
        "tasks/8-1-latest-0-answerable-0/1/dialogue.jsonl",
        "tasks/8-1-latest-0-answerable-0/1/.render.done",
    ]
    assert removed == written[::-1]
    assert files(tmp_path) == {}


def test_a_render_failed_task_is_written_its_report_alone(
    task: Task, tmp_path: Path
) -> None:
    place = TaskPlace(SIMPLEST, 1)

    write_render(tmp_path, place, task.parameters, ["b", "a", "b"], (), None)

    assert files(tmp_path) == {
        "reports/8-1-latest-0-answerable-0/1.render.json": (
            b'{\n  "render_failed": true,\n  "models": [\n    "a",\n'
            b'    "b"\n  ],\n  "regeneration": []\n}\n'
        )
    }


# The simplest cell's task of index 1, under the batch.
_TASK = "tasks/8-1-latest-0-answerable-0/1"


def _rendered(benchmark: Benchmark, task: Task, batch: Path) -> TaskPlace:
    """Build and render the task in the batch, each session's turns its own."""

    place = TaskPlace(SIMPLEST, 1)
    write_task(benchmark, batch, BATCH_SEED, place, task, ())
    mark_done(batch, place, Pass.BUILD)
    # The first session's turns quote and span lines, which its JSON string
    # escapes.
    turns = ['user: I said "hello"\nagent: Hi.'] + [
        f"user: turn {index}" for index in range(2, 9)
    ]
    lines = dialogue_lines(task.challenge.merged_log.sessions, turns)
    write_render(batch, place, task.parameters, ["m"], (), lines)
    mark_done(batch, place, Pass.RENDER)

    return place


def test_a_rendered_tasks_twins_read_back_as_the_lines_written(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    place = _rendered(benchmark, task, tmp_path)
    directory = tmp_path / _TASK
    graph = (directory / "graph.jsonl").read_text(encoding="utf-8")
    dialogue = (directory / "dialogue.jsonl").read_text(encoding="utf-8")

    graph_texts = read_graph_twin(tmp_path, place)
    dialogue_texts = read_dialogue_twin(tmp_path, place)

    # Session by session: each line as written, without its newline.
    assert graph_texts == SessionTexts(
        dict(enumerate(graph.split("\n")[:-1], start=1))
    )
    assert dialogue_texts == SessionTexts(
        {
            index: json.loads(line)
            for index, line in enumerate(dialogue.split("\n")[:-1], start=1)
        }
    )
    assert len(graph_texts.texts) == len(dialogue_texts.texts) == 8


def test_a_dialogue_text_is_plain_and_opens_with_its_sessions_header(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    place = _rendered(benchmark, task, tmp_path)

    texts = read_dialogue_twin(tmp_path, place).texts_for([1, 8])

    assert texts == (
        'S-01 · 20 June 2024\nuser: I said "hello"\nagent: Hi.',
        "S-08 · 17 July 2024\nuser: turn 8",
    )


@pytest.mark.parametrize(
    ("name", "text", "refusal"),
    [
        pytest.param(
            "graph.jsonl",
            '{"id": "S-01"}\n{"id": \n',
            "line 2 is not JSON",
            id="graph, a line not JSON",
        ),
        pytest.param(
            "graph.jsonl",
            '{"id": "S-01"}\n["S-02"]\n',
            "line 2 has no session label",
            id="graph, a line not an object",
        ),
        pytest.param(
            "graph.jsonl",
            '{"edges": []}\n',
            "line 1 has no session label",
            id="graph, a block without its id",
        ),
        pytest.param(
            "graph.jsonl",
            '{"id": "S-1"}\n',
            "line 1 has no session label",
            id="graph, an id not a label",
        ),
        pytest.param(
            "graph.jsonl",
            '{"id": "S-02"}\n{"id": "S-01"}\n',
            "line 1 is session 2, not 1",
            id="graph, out of order",
        ),
        pytest.param(
            "graph.jsonl",
            '{"id": "S-01"}\n{"id": "S-03"}\n',
            "line 2 is session 3, not 2",
            id="graph, a gap",
        ),
        pytest.param(
            "graph.jsonl",
            '{"id": "S-01"}',
            "line 1 has no newline",
            id="graph, cut short",
        ),
        pytest.param(
            "dialogue.jsonl",
            '"S-01 · 20 June 2024\\nuser: hi"\n"S-02\n',
            "line 2 is not JSON",
            id="dialogue, a line not JSON",
        ),
        pytest.param(
            "dialogue.jsonl",
            '{"id": "S-01"}\n',
            "line 1 has no session label",
            id="dialogue, a line not a string",
        ),
        pytest.param(
            "dialogue.jsonl",
            '"S-01\\nuser: hi"\n',
            "line 1 has no session label",
            id="dialogue, a header without its date",
        ),
        pytest.param(
            "dialogue.jsonl",
            '"S-02 · 28 June 2024\\nuser: hi"\n',
            "line 1 is session 2, not 1",
            id="dialogue, out of place",
        ),
    ],
)
def test_a_twin_with_a_line_broken_or_out_of_place_is_refused_naming_it(
    tmp_path: Path, name: str, text: str, refusal: str
) -> None:
    write_files(tmp_path, {f"{_TASK}/{name}": text.encode()})
    read = read_graph_twin if name == "graph.jsonl" else read_dialogue_twin

    with pytest.raises(SavedTaskError) as refused:
        read(tmp_path, TaskPlace(SIMPLEST, 1))

    assert str(refused.value).startswith(
        f"{tmp_path / _TASK / name}: {refusal}"
    )


def test_a_missing_twin_is_refused_by_its_path(tmp_path: Path) -> None:
    place = TaskPlace(SIMPLEST, 1)

    for read, name in (
        (read_graph_twin, "graph.jsonl"),
        (read_dialogue_twin, "dialogue.jsonl"),
    ):
        with pytest.raises(SavedTaskError, match=re.escape(name)):
            read(tmp_path, place)


@pytest.mark.parametrize(
    ("held", "failed"),
    [
        pytest.param(set(), False, id="not built"),
        pytest.param({".build.done"}, False, id="built, not rendered"),
        pytest.param(
            {".build.done", "dialogue.jsonl"},
            False,
            id="dialogue written, not yet marked",
        ),
        pytest.param(
            {".build.done", "dialogue.jsonl", ".render.done"},
            False,
            id="rendered",
        ),
        pytest.param({".build.done", ".render.done"}, True, id="render failed"),
    ],
)
def test_a_render_failed_task_is_told_apart_from_any_other(
    tmp_path: Path, held: set[str], failed: bool
) -> None:
    write_files(tmp_path, {f"{_TASK}/{name}": b"" for name in held})

    assert is_render_failed(tmp_path, TaskPlace(SIMPLEST, 1)) is failed


def test_a_tasks_metadata_is_read_alone_whatever_else_its_file_holds(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    place = TaskPlace(SIMPLEST, 1)
    path = write_task(benchmark, tmp_path, BATCH_SEED, place, task, ())
    saved = _filled(read_task(benchmark, tmp_path, place))

    def unreadable_spec_and_key(document: dict[str, Any]) -> None:
        """Leave the metadata, and nothing a task reader could read."""

        document["target_spec"] = "unreadable"
        document["evaluation_key"] = None

    _rewritten(path, unreadable_spec_and_key)

    assert metadata(tmp_path, place) == saved.metadata


def test_a_task_file_without_metadata_is_refused_by_name(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    place = TaskPlace(SIMPLEST, 1)
    path = write_task(benchmark, tmp_path, BATCH_SEED, place, task, ())
    _rewritten(path, lambda document: document.pop("metadata"))

    with pytest.raises(SavedTaskError) as refusal:
        metadata(tmp_path, place)

    assert str(refusal.value) == f"{path}: metadata is missing"


def test_a_bad_metadata_field_is_refused_by_file_and_field(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    place = TaskPlace(SIMPLEST, 1)
    path = write_task(benchmark, tmp_path, BATCH_SEED, place, task, ())
    _rewritten(path, lambda document: document["metadata"].pop("task_seed"))

    with pytest.raises(SavedTaskError) as refusal:
        metadata(tmp_path, place)

    assert str(refusal.value).startswith(f"{path}: metadata.task_seed ")


# The question file of the simplest cell's task of index 1, under the batch.
_QUESTION = f"{_TASK}/question.json"


def test_a_built_tasks_key_reads_back_equal_to_the_one_written(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    place = TaskPlace(SIMPLEST, 1)
    write_task(benchmark, tmp_path, BATCH_SEED, place, task, ())

    key = read_evaluation_key(benchmark, tmp_path, place)

    assert key == task.challenge.evaluation_key
    # Typed through the pack's value classes, not left as its written form.
    assert key.gold == MonetaryAmount(Decimal("0.00"))


def test_a_tasks_key_is_read_alone_whatever_its_target_spec(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    place = TaskPlace(SIMPLEST, 1)
    path = write_task(benchmark, tmp_path, BATCH_SEED, place, task, ())
    _rewritten(path, lambda document: document.update(target_spec="unreadable"))

    assert (
        read_evaluation_key(benchmark, tmp_path, place)
        == task.challenge.evaluation_key
    )


def test_a_bad_key_field_is_refused_by_file_and_field(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    place = TaskPlace(SIMPLEST, 1)
    path = write_task(benchmark, tmp_path, BATCH_SEED, place, task, ())
    _rewritten(path, lambda document: document["evaluation_key"].pop("gold"))

    with pytest.raises(SavedTaskError) as refusal:
        read_evaluation_key(benchmark, tmp_path, place)

    assert str(refusal.value).startswith(f"{path}: evaluation_key.gold ")


def test_a_built_tasks_question_reads_back_as_written(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    place = TaskPlace(SIMPLEST, 1)
    write_task(benchmark, tmp_path, BATCH_SEED, place, task, ())

    question = read_question(tmp_path, place)

    assert question == FormulatedQuestion(
        "What is the monthly fee on the checking account ending 9552?",
        AskedRelation("DEPOSIT_ACCOUNT", "hasMonthlyFee"),
    )


def test_a_bad_question_file_is_refused_by_file_and_field(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    place = TaskPlace(SIMPLEST, 1)
    write_task(benchmark, tmp_path, BATCH_SEED, place, task, ())
    path = tmp_path / _QUESTION
    _rewritten(path, lambda document: document["asked"].pop("relation"))

    with pytest.raises(SavedTaskError) as refusal:
        read_question(tmp_path, place)

    assert str(refusal.value).startswith(f"{path}: asked.relation ")


def _types_within(hint: object, seen: set[object]) -> set[object]:
    """Every type the hint can hold, through containers and dataclass fields."""

    if hint in seen:
        return seen
    seen.add(hint)
    for argument in get_args(hint):
        _types_within(argument, seen)
    if isinstance(hint, type) and is_dataclass(hint):
        for field_hint in get_type_hints(hint).values():
            _types_within(field_hint, seen)

    return seen


@pytest.mark.parametrize("reader", [read_evaluation_key, read_question])
def test_neither_reader_returns_anything_that_holds_a_target_spec(
    reader: Callable[..., object],
) -> None:
    returned = get_type_hints(reader)["return"]

    assert TargetSpec not in _types_within(returned, set())


def test_an_unfilled_task_has_no_key_and_no_question(
    benchmark: Benchmark, unfilled: UnfilledTask, tmp_path: Path
) -> None:
    place = TaskPlace(SIMPLEST, 1)
    path = write_task(benchmark, tmp_path, BATCH_SEED, place, unfilled, ())

    with pytest.raises(SavedTaskError) as no_key:
        read_evaluation_key(benchmark, tmp_path, place)
    with pytest.raises(SavedTaskError) as no_question:
        read_question(tmp_path, place)

    assert str(no_key.value) == f"{path}: evaluation_key is missing"
    assert str(no_question.value).startswith(f"{tmp_path / _QUESTION}: ")


def test_a_rebuild_compared_with_its_untouched_saved_task_matches(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    place = TaskPlace(SIMPLEST, 1)
    write_task(benchmark, tmp_path, BATCH_SEED, place, task, ())
    rebuild = metadata(tmp_path, place).quick_rebuild

    comparison = compare(
        benchmark,
        tmp_path,
        place,
        rebuild,
        _rebuilt(benchmark, rebuild),
    )

    assert comparison == Comparison(Agreement.MATCHES)


def test_a_written_task_is_left_for_the_run_to_mark(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    write_task(
        benchmark, tmp_path, BATCH_SEED, TaskPlace(SIMPLEST, 1), task, ()
    )

    # Every file of a filled task is written, and no marker.
    assert sorted(files(tmp_path)) == [
        "reports/8-1-latest-0-answerable-0/1.json",
        "tasks/8-1-latest-0-answerable-0/1/graph.jsonl",
        "tasks/8-1-latest-0-answerable-0/1/question.json",
        "tasks/8-1-latest-0-answerable-0/1/task.json",
    ]


def _report(batch: Path, cell: str, index: int) -> dict[str, Any]:
    """The task's report file, parsed."""

    path = batch / "reports" / cell / f"{index}.json"

    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def test_every_task_filled_or_not_has_a_report_per_backbone_draw(
    benchmark: Benchmark, batch: Path
) -> None:
    # The refused cell's tasks drew the committed config's cap of 5.
    draws = {
        ("8-1-latest-0-answerable-0", 0): 1,
        ("8-1-latest-0-answerable-0", 1): 1,
        ("8-2-latest-0-answerable-0", 0): 5,
        ("8-2-latest-0-answerable-0", 1): 5,
    }

    retries: list[dict[str, Any]] = []
    for (cell, index), count in draws.items():
        report = _report(batch, cell, index)
        assert list(report) == ["draws", "regeneration"]
        assert len(report["draws"]) == count
        for draw in report["draws"]:
            assert list(draw) == ["generation", "construction"]
            assert list(draw["generation"])[:2] == ["key", "sessions"]
            assert list(draw["construction"])[:2] == ["candidates", "refusals"]
            retries.extend(draw["construction"]["retries"])

    # A retry's reason is any stage's, so it is written with its
    # enumeration's name, as a regeneration record's is.
    assert retries
    assert all(
        list(retry["reason"]) == ["enumeration", "value"] for retry in retries
    )


def test_a_task_that_redrew_has_a_report_entry_per_draw(
    benchmark: Benchmark, tmp_path: Path
) -> None:
    tried: set[int] = set()

    def refusing_first_draws(
        base: Log,
        pack: LoadedPack,
        config: BenchmarkConfig,
        spec: ChallengeSpec,
        task_seed: int,
    ) -> Challenge | NoCandidateLeft:
        """Construction, finding no candidate on a task's first backbone."""

        outcome = construct_challenge(base, pack, config, spec, task_seed)
        if task_seed not in tried:
            tried.add(task_seed)
            return NoCandidateLeft(outcome.report)

        return outcome

    write_batch(
        benchmark,
        BatchParameters(BATCH_SEED, (SIMPLEST,), 1),
        tmp_path,
        builder=TaskBuilder(construction=refusing_first_draws),
    )

    saved = _filled(read_task(benchmark, tmp_path, TaskPlace(SIMPLEST, 0)))
    report = _report(tmp_path, "8-1-latest-0-answerable-0", 0)
    assert saved.metadata.backbone_draws == 2
    assert len(report["draws"]) == 2
    # The first draw's backbone and the one the task ended on.
    assert [draw["generation"]["key"]["seed"] for draw in report["draws"]] == [
        13449448939237981179,
        3093788532437355734,
    ]
    assert (
        saved.metadata.first_scenario_seed,
        saved.metadata.ended_on_scenario_seed,
    ) == (13449448939237981179, 3093788532437355734)


class _Colour(StrEnum):
    """An enumeration no saved shape uses."""

    RED = auto()


def test_a_task_written_at_another_cells_place_writes_nothing(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="another cell"):
        write_task(
            benchmark, tmp_path, BATCH_SEED, TaskPlace(REFUSED, 1), task, ()
        )

    assert files(tmp_path) == {}


def test_a_writer_failing_after_the_report_leaves_no_task_file_or_marker(
    benchmark: Benchmark,
    task: Task,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_text = Path.write_text

    def failing_on_the_task(path: Path, data: str, **kwargs: Any) -> int:
        """Write a report as usual, and fail on the task."""

        if path.name.startswith("task.json"):
            raise OSError("disk full")
        return write_text(path, data, **kwargs)

    monkeypatch.setattr(Path, "write_text", failing_on_the_task)

    with pytest.raises(OSError, match="disk full"):
        write_task(
            benchmark, tmp_path, BATCH_SEED, TaskPlace(SIMPLEST, 1), task, ()
        )

    assert list(files(tmp_path)) == ["reports/8-1-latest-0-answerable-0/1.json"]


def test_a_batch_without_its_reports_still_reads_back_and_lists(
    benchmark: Benchmark, batch: Path, tmp_path: Path
) -> None:
    copy = tmp_path / "batch"
    shutil.copytree(batch, copy)
    shutil.rmtree(copy / "reports")

    listing = list_batch(benchmark, copy)

    assert listing.tasks == (
        ListedTask(TaskPlace(SIMPLEST, 0), filled=True),
        ListedTask(TaskPlace(SIMPLEST, 1), filled=True),
        ListedTask(TaskPlace(REFUSED, 0), filled=False),
        ListedTask(TaskPlace(REFUSED, 1), filled=False),
    )
    for task in listing.tasks:
        saved = read_task(benchmark, copy, task.place)
        assert saved == read_task(benchmark, batch, task.place)


def _reason_forms(
    records: Sequence[RegenerationRecord[Any]],
) -> list[tuple[str, str, str, str, str, bool]]:
    """Each record's stage, level, reason by enumeration, and outcome."""

    return [
        (
            record.retry.stage.value,
            record.retry.level.value,
            type(record.retry.reason).__name__,
            record.retry.reason.value,
            record.retry.outcome.value,
            record.retry.changes_content,
        )
        for record in records
    ]


def test_a_tasks_report_holds_its_regeneration_records_in_the_order_logged(
    benchmark: Benchmark, batch: Path
) -> None:
    task = TaskBuilder(construction=refusing_one_cell).build(
        benchmark, task_parameters(BATCH_SEED, REFUSED, 0)
    )

    written = _report(batch, "8-2-latest-0-answerable-0", 0)["regeneration"]

    assert [
        (
            entry["stage"],
            entry["level"],
            entry["reason"]["enumeration"],
            entry["reason"]["value"],
            entry["outcome"],
            entry["changes_content"],
        )
        for entry in written
    ] == _reason_forms(regeneration_records(task))
    # The cap's last draw, after that draw's construction retries.
    assert written[-1] == {
        "cell": {
            "num_sessions": 8,
            "versions": 2,
            "mode": "latest",
            "lures": 0,
            "status": "answerable",
            "hops": 0,
        },
        "index": 0,
        "stage": "task_builder",
        "level": "backbone",
        "reason": {
            "enumeration": "RedrawReason",
            "value": "no_candidate_left",
        },
        "outcome": "failed",
        "changes_content": True,
    }


def test_the_regeneration_log_has_a_line_per_record_by_cell_then_index(
    batch: Path,
) -> None:
    lines = (batch / "reports" / "regeneration_log.jsonl").read_text(
        encoding="utf-8"
    )
    places = [
        (record["cell"]["versions"], record["index"])
        for record in map(json.loads, lines.splitlines())
    ]

    assert lines.endswith("}\n")
    # Each task's records together, the tasks in the order written.
    assert [
        place
        for position, place in enumerate(places)
        if position == 0 or places[position - 1] != place
    ] == [(1, 0), (1, 1), (2, 0), (2, 1)]


def test_a_built_batchs_log_is_its_build_reports_records_line_by_line(
    batch: Path,
) -> None:
    records = [
        record
        for cell in ("8-1-latest-0-answerable-0", "8-2-latest-0-answerable-0")
        for index in range(2)
        for record in _report(batch, cell, index)["regeneration"]
    ]

    written = (batch / "reports" / "regeneration_log.jsonl").read_bytes()

    # Compact, in batch order, one record a line: the bytes a batch built
    # before any render report existed holds.
    assert written == (
        "".join(
            json.dumps(record, ensure_ascii=False) + "\n" for record in records
        ).encode()
    )
    # The last task's last record, byte for byte, as such a batch wrote it.
    assert written.endswith(
        b'\n{"cell": {"num_sessions": 8, "versions": 2, "mode": "latest",'
        b' "lures": 0, "status": "answerable", "hops": 0}, "index": 1,'
        b' "stage": "task_builder", "level": "backbone", "reason":'
        b' {"enumeration": "RedrawReason", "value": "no_candidate_left"},'
        b' "outcome": "failed", "changes_content": true}\n'
    )


def test_the_regeneration_log_reads_back_equal_to_one_built_in_memory(
    benchmark: Benchmark, batch: Path
) -> None:
    _, built = build_batch(
        benchmark,
        BatchParameters(BATCH_SEED, (SIMPLEST, REFUSED), 2),
        builder=TaskBuilder(construction=refusing_one_cell),
    )
    places = {
        task_parameters(BATCH_SEED, cell, index): TaskPlace(cell, index)
        for cell in (SIMPLEST, REFUSED)
        for index in range(2)
    }

    read = read_regeneration_log(batch).records

    # Each redrawing task drew the committed config's cap of 5.
    assert [record.retry.reason for record in read].count(
        RedrawReason.NO_CANDIDATE_LEFT
    ) == 8
    assert read == tuple(
        RegenerationRecord(places[record.task], record.retry)
        for record in built.records
    )
    # Equal members of two enumerations sharing a value would pass the above.
    assert _reason_forms(read) == _reason_forms(built.records)


def _retrying(*retries: Retry) -> ChallengeConstruction:
    """Construction, its report holding only those retries."""

    def construction(
        base: Log,
        pack: LoadedPack,
        config: BenchmarkConfig,
        spec: ChallengeSpec,
        task_seed: int,
    ) -> Challenge | NoCandidateLeft:
        """The real construction, its retries replaced."""

        outcome = construct_challenge(base, pack, config, spec, task_seed)
        report = replace(outcome.report, retries=retries)

        return replace(outcome, report=report)

    return construction


def _retry(
    reason: Enum,
    level: Level,
    stage: Stage = Stage.CHALLENGE_CONSTRUCTION,
    changes_content: bool = True,
) -> Retry:
    """A failed retry of the stage for the reason, at the level."""

    return Retry(
        stage, level, reason, Outcome.FAILED, changes_content=changes_content
    )


# Two reasons of one value, from two enumerations.
_SHARING_A_VALUE = (
    _retry(PlacementRefusal.ANCHOR_TOO_CLOSE, Level.SESSION),
    _retry(DecoyFailure.ANCHOR_TOO_CLOSE, Level.BINDING),
)


@pytest.mark.parametrize(
    ("reason", "problem"),
    [
        (
            {"enumeration": "Colour", "value": "anchor_too_close"},
            "line 2.reason.enumeration names no known enumeration: 'Colour'",
        ),
        (
            {"enumeration": "DecoyFailure", "value": "predicate"},
            "line 2.reason.value is no DecoyFailure: 'predicate'",
        ),
    ],
    ids=["enumeration", "value"],
)
def test_an_unknown_reason_is_refused_by_file_and_line(
    benchmark: Benchmark, tmp_path: Path, reason: dict[str, str], problem: str
) -> None:
    write_batch(
        benchmark,
        BatchParameters(BATCH_SEED, (SIMPLEST,), 1),
        tmp_path,
        builder=TaskBuilder(construction=_retrying(*_SHARING_A_VALUE)),
    )
    path = tmp_path / "reports" / "regeneration_log.jsonl"
    first, second = path.read_text(encoding="utf-8").splitlines()
    record = json.loads(second)
    record["reason"] = reason
    path.write_text(f"{first}\n{json.dumps(record)}\n", encoding="utf-8")

    with pytest.raises(SavedTaskError) as refused:
        read_regeneration_log(tmp_path)

    assert str(refused.value) == f"{path}: {problem}"


def test_a_reason_of_no_known_enumeration_is_refused_when_written(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    record = RegenerationRecord(
        task.parameters,
        Retry(
            Stage.CHALLENGE_CONSTRUCTION,
            Level.SESSION,
            _Colour.RED,
            Outcome.FAILED,
            changes_content=True,
        ),
    )

    with pytest.raises(TypeError, match="for reason _Colour"):
        write_task(
            benchmark,
            tmp_path,
            BATCH_SEED,
            TaskPlace(SIMPLEST, 1),
            task,
            [record],
        )


def test_a_rendering_record_of_every_level_and_reason_reads_back_equal(
    benchmark: Benchmark, tmp_path: Path
) -> None:
    # Logged by construction only to reach the written form: nothing logs
    # a rendering record yet. Only a render-failed task leaves the dataset;
    # the rest change wording.
    retries = tuple(
        _retry(
            reason,
            level,
            Stage.RENDERING,
            changes_content=level is Level.TASK,
        )
        for level in (Level.TURN, Level.SESSION, Level.TASK)
        for reason in RenderingFailure
    )
    write_batch(
        benchmark,
        BatchParameters(BATCH_SEED, (SIMPLEST,), 1),
        tmp_path,
        builder=TaskBuilder(construction=_retrying(*retries)),
    )

    read = read_regeneration_log(tmp_path).records

    assert _reason_forms(read) == [
        (
            "rendering",
            retry.level.value,
            "RenderingFailure",
            retry.reason.value,
            "failed",
            retry.level is Level.TASK,
        )
        for retry in retries
    ]


@pytest.mark.parametrize(
    "reasons", _REASONS.values(), ids=lambda reasons: reasons.__name__
)
def test_every_listed_reason_reads_back_equal(
    benchmark: Benchmark, tmp_path: Path, reasons: type[Enum]
) -> None:
    # One enumeration a batch: the log refuses two sharing a value at one
    # stage and level. Neither stage nor level bears on reading a reason.
    retries = tuple(_retry(reason, Level.SESSION) for reason in reasons)
    write_batch(
        benchmark,
        BatchParameters(BATCH_SEED, (SIMPLEST,), 1),
        tmp_path,
        builder=TaskBuilder(construction=_retrying(*retries)),
    )

    read = read_regeneration_log(tmp_path).records

    # By enumeration too: a member equals another's of its value.
    assert [(type(record.retry.reason), record.retry) for record in read] == [
        (reasons, retry) for retry in retries
    ]


# A hops 1 cell whose task of index 2 asks the effective date of the
# transaction a service case is about: a `DayOffset` relation.
EFFECTIVE_DATE_ASKED = (
    replace(SIMPLEST, spec=replace(SIMPLEST.spec, hops=1)),
    2,
)


def test_a_task_asking_a_day_offset_reads_back_with_calendar_dates(
    benchmark: Benchmark, tmp_path: Path
) -> None:
    place = TaskPlace(*EFFECTIVE_DATE_ASKED)
    task = _built(
        TaskBuilder().build(
            benchmark, task_parameters(BATCH_SEED, *EFFECTIVE_DATE_ASKED)
        )
    )
    write_task(benchmark, tmp_path, BATCH_SEED, place, task, ())

    saved = _filled(read_task(benchmark, tmp_path, place))

    key = task.challenge.evaluation_key
    selector = task.challenge.target_spec.selector
    assert selector.anchor.type == SERVICE_CASE
    assert selector.path == (Hop(IS_ABOUT, Direction.FORWARD, TRANSACTION),)
    assert key.asked == AskedRelation(TRANSACTION, EFFECTIVE_DATE)
    # Gold and every other holder's value are dates, never offsets.
    assert isinstance(key.gold, CalendarDate)
    assert key.other_holders
    assert all(
        isinstance(version.value, CalendarDate)
        for holder in key.other_holders
        for version in holder.versions
    )
    assert saved.metadata.full_rebuild.parameters == task.parameters
    assert saved.target_spec == task.challenge.target_spec
    assert saved.evaluation_key == key
