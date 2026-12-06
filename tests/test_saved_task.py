import datetime
import json
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields, replace
from decimal import Decimal
from enum import Enum, StrEnum, auto
from pathlib import Path
from typing import Any, cast

import pytest

from mbench.challenge.construction import (
    AskedRelation,
    Challenge,
    DecoyFailure,
    Hop,
    NoCandidateLeft,
    PlacementRefusal,
    Provenance,
    construct_challenge,
)
from mbench.challenge.cue import CueForm
from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.config import BenchmarkConfig, Cell
from mbench.core.records.log import Log
from mbench.core.regeneration_log import (
    Level,
    Outcome,
    RegenerationLog,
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
from mbench.questions.formulation import formulate
from mbench.rendering.broker import RenderingFailure
from mbench.saved_task import (
    Agreement,
    BatchRefusedError,
    Comparison,
    ListedTask,
    Rebuild,
    RebuildWay,
    SavedTask,
    SavedTaskError,
    TaskFailedError,
    UnfilledSavedTask,
    list_batch,
    read_regeneration_log,
    read_task,
    write_batch,
    write_task,
)
from mbench.startup import COMMITTED_CONFIG, Benchmark, load_benchmark
from mbench.task import (
    BatchParameters,
    TaskPlace,
    task_on,
    task_parameters,
)
from mbench.task_builder import (
    ChallengeConstruction,
    RedrawReason,
    Task,
    UnfilledTask,
    build_batch,
    build_task,
)
from tests.batches import (
    REFUSED,
    SIMPLEST,
    refusing_one_cell,
    write_mixed_batch,
)
from tests.directory import files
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
        build_task(
            benchmark,
            task_parameters(BATCH_SEED, SIMPLEST, 1),
            RegenerationLog(),
        )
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


def test_a_saved_task_holds_its_metadata_target_spec_and_key(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    path = write_task(
        benchmark, tmp_path, BATCH_SEED, TaskPlace(SIMPLEST, 1), task, ()
    )
    saved = json.loads(path.read_text())

    assert list(saved) == ["metadata", "target_spec", "evaluation_key"]
    assert saved["metadata"] == {
        "cell": {
            "num_sessions": 8,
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
def redrawn(
    benchmark: Benchmark, tmp_path_factory: pytest.TempPathFactory
) -> SavedTask:
    """The simplest cell's task of index 0, saved after one redraw."""

    built = _built(
        build_task(
            benchmark,
            task_parameters(BATCH_SEED, SIMPLEST, 0),
            RegenerationLog(),
            construction=_refusing_the_first(),
        )
    )
    out = tmp_path_factory.mktemp("redrawn")
    write_task(benchmark, out, BATCH_SEED, TaskPlace(SIMPLEST, 0), built, ())

    return _filled(read_task(benchmark, out, TaskPlace(SIMPLEST, 0)))


def _rebuilt(
    benchmark: Benchmark,
    rebuild: Rebuild,
    construction: ChallengeConstruction = construct_challenge,
) -> Task | UnfilledTask:
    """The task the rebuild gives."""

    return build_task(
        benchmark,
        rebuild.parameters,
        RegenerationLog(),
        construction=construction,
        draws=rebuild.draws,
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
            "covariates",
            "named",
        ),
        metadata=("ended_on_scenario_seed", "backbone_draws"),
    )


def test_a_rebuild_differing_in_a_key_field_names_it(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    write_task(
        benchmark, tmp_path, BATCH_SEED, TaskPlace(SIMPLEST, 1), task, ()
    )
    saved = _filled(read_task(benchmark, tmp_path, TaskPlace(SIMPLEST, 1)))
    built = task.challenge
    rekeyed = replace(
        task,
        challenge=replace(
            built, evaluation_key=replace(built.evaluation_key, gold=None)
        ),
    )

    assert saved.compare(saved.metadata.quick_rebuild, rekeyed) == Comparison(
        Agreement.DIFFERS, evaluation_key=("gold",)
    )


def test_a_saved_task_whose_rebuild_is_unfilled_no_longer_builds(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    write_task(
        benchmark, tmp_path, BATCH_SEED, TaskPlace(SIMPLEST, 1), task, ()
    )
    saved = _filled(read_task(benchmark, tmp_path, TaskPlace(SIMPLEST, 1)))
    rebuild = saved.metadata.quick_rebuild

    unfilled = UnfilledTask(rebuild.parameters, ())

    assert saved.compare(rebuild, unfilled) == Comparison(
        Agreement.NO_LONGER_BUILDS
    )


def _unfilled_saved(
    benchmark: Benchmark, unfilled: UnfilledTask, tmp_path: Path
) -> UnfilledSavedTask:
    """The unfilled task, saved and read back."""

    write_task(
        benchmark, tmp_path, BATCH_SEED, TaskPlace(SIMPLEST, 1), unfilled, ()
    )
    saved = read_task(benchmark, tmp_path, TaskPlace(SIMPLEST, 1))
    assert isinstance(saved, UnfilledSavedTask), saved

    return saved


def test_a_saved_unfilled_task_whose_full_rebuild_builds_now_builds(
    benchmark: Benchmark, unfilled: UnfilledTask, task: Task, tmp_path: Path
) -> None:
    saved = _unfilled_saved(benchmark, unfilled, tmp_path)

    assert saved.compare(saved.metadata.full_rebuild, task) == Comparison(
        Agreement.NOW_BUILDS
    )


def test_a_saved_unfilled_task_still_unfilled_matches(
    benchmark: Benchmark, unfilled: UnfilledTask, tmp_path: Path
) -> None:
    saved = _unfilled_saved(benchmark, unfilled, tmp_path)
    rebuild = saved.metadata.full_rebuild

    assert rebuild.draws == 5
    assert saved.compare(rebuild, unfilled) == MATCHES


def test_an_unfilled_task_has_no_quick_rebuild(
    benchmark: Benchmark, unfilled: UnfilledTask, tmp_path: Path
) -> None:
    saved = _unfilled_saved(benchmark, unfilled, tmp_path)

    with pytest.raises(ValueError, match="no backbone took the task"):
        _ = saved.metadata.quick_rebuild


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


# A dated cell of four versions asked through a hop, with two lures: its
# tasks fill the path, the lookalikes and the versions.
DATED_HOP_LURES = Cell(
    num_sessions=8,
    spec=ChallengeSpec(
        versions=4,
        mode=Mode.DATED,
        lures=2,
        status=Status.ANSWERABLE,
        hops=1,
    ),
)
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
            build_task(
                benchmark,
                task_parameters(BATCH_SEED, cell, index),
                RegenerationLog(),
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


# A conflicting task, whose gold is a set of two amounts.
CONFLICTING = (
    replace(SIMPLEST, spec=replace(SIMPLEST.spec, status=Status.CONFLICTING)),
    1,
)
# An absent task with counted lures, so its absence has lure relations.
ABSENT = (
    replace(
        DATED_HOP_LURES,
        spec=replace(DATED_HOP_LURES.spec, status=Status.ABSENT),
    ),
    0,
)


@pytest.fixture(scope="module")
def conflicting(benchmark: Benchmark) -> Task:
    """A conflicting task, built once for the module."""

    return _built(
        build_task(
            benchmark,
            task_parameters(BATCH_SEED, *CONFLICTING),
            RegenerationLog(),
        )
    )


@pytest.fixture(scope="module")
def absent(benchmark: Benchmark) -> Task:
    """An absent task, built once for the module."""

    return _built(
        build_task(
            benchmark, task_parameters(BATCH_SEED, *ABSENT), RegenerationLog()
        )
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

    outcome = build_task(
        benchmark,
        task_parameters(BATCH_SEED, SIMPLEST, 1),
        RegenerationLog(),
        construction=_no_candidate,
    )
    assert isinstance(outcome, UnfilledTask)

    return outcome


def test_an_unfilled_task_is_saved_with_its_metadata_only(
    benchmark: Benchmark, unfilled: UnfilledTask, tmp_path: Path
) -> None:
    path = write_task(
        benchmark, tmp_path, BATCH_SEED, TaskPlace(SIMPLEST, 1), unfilled, ()
    )

    assert list(json.loads(path.read_text())) == ["metadata"]


def test_an_unfilled_task_ended_on_no_seed_and_drew_the_cap(
    benchmark: Benchmark, unfilled: UnfilledTask, tmp_path: Path
) -> None:
    path = write_task(
        benchmark, tmp_path, BATCH_SEED, TaskPlace(SIMPLEST, 1), unfilled, ()
    )
    metadata = json.loads(path.read_text())["metadata"]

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
        construction=refusing_one_cell,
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


def test_a_batch_is_marked_partial_until_its_last_task_is_written(
    benchmark: Benchmark, tmp_path: Path
) -> None:
    markers: list[tuple[bool, bool]] = []

    def watching(
        base: Log,
        pack: LoadedPack,
        config: BenchmarkConfig,
        spec: ChallengeSpec,
        task_seed: int,
    ) -> Challenge | NoCandidateLeft:
        """Construction, noting which marker the batch has as it builds."""

        markers.append(
            (
                (tmp_path / "batch.partial.json").exists(),
                (tmp_path / "batch.json").exists(),
            )
        )

        return construct_challenge(base, pack, config, spec, task_seed)

    write_batch(
        benchmark,
        BatchParameters(BATCH_SEED, (SIMPLEST,), 2),
        tmp_path,
        construction=watching,
    )

    assert markers == [(True, False), (True, False)]
    assert (tmp_path / "batch.json").is_file()
    assert not (tmp_path / "batch.partial.json").exists()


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


def _holding(directory: Path, name: str) -> None:
    """Put the named file, or the directory a trailing slash names, there."""

    if name.endswith("/"):
        (directory / name).mkdir()
    else:
        (directory / name).write_text("mine")


@pytest.mark.parametrize("contents", [[], ["notes.txt"], ["tasks/"]])
def test_a_path_that_is_no_batch_is_refused_when_listed(
    benchmark: Benchmark, tmp_path: Path, contents: list[str]
) -> None:
    for name in contents:
        _holding(tmp_path, name)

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


def _never_built(
    base: Log,
    pack: LoadedPack,
    config: BenchmarkConfig,
    spec: ChallengeSpec,
    task_seed: int,
) -> NoCandidateLeft:
    """Construction that a refused batch must never reach."""

    raise AssertionError("a refused batch built a task")


@pytest.mark.parametrize(
    "held", ["notes.txt", ".hidden", "tasks/", "batch.partial.json"]
)
def test_a_directory_holding_anything_is_refused_before_writing(
    benchmark: Benchmark, tmp_path: Path, held: str
) -> None:
    _holding(tmp_path, held)
    before = sorted(tmp_path.rglob("*"))

    with pytest.raises(BatchRefusedError, match=f"{tmp_path}: holds files"):
        write_batch(
            benchmark,
            BatchParameters(BATCH_SEED, (SIMPLEST,), 1),
            tmp_path,
            construction=_never_built,
        )

    assert sorted(tmp_path.rglob("*")) == before


def test_a_file_is_refused_as_a_batch_directory(
    benchmark: Benchmark, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    out.write_text("mine")

    with pytest.raises(BatchRefusedError, match=f"{out}: is no directory"):
        write_batch(
            benchmark,
            BatchParameters(BATCH_SEED, (SIMPLEST,), 1),
            out,
            construction=_never_built,
        )

    assert out.read_text() == "mine"


@pytest.mark.parametrize("exists", [True, False])
def test_an_empty_or_missing_directory_takes_a_batch(
    benchmark: Benchmark, tmp_path: Path, exists: bool
) -> None:
    out = tmp_path / "a" / "out"
    if exists:
        out.mkdir(parents=True)

    # No task, so the test builds none.
    write_batch(benchmark, BatchParameters(BATCH_SEED, (SIMPLEST,), 0), out)

    assert files(out) == {
        "batch.json": (
            b'{\n  "batch_seed": 7,\n  "cells": [\n    {\n'
            b'      "num_sessions": 8,\n      "versions": 1,\n'
            b'      "mode": "latest",\n      "lures": 0,\n'
            b'      "status": "answerable",\n      "hops": 0\n    }\n'
            b'  ],\n  "tasks_per_cell": 0\n}\n'
        ),
        "reports/regeneration_log.jsonl": b"",
    }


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


def test_a_writer_failing_on_the_question_leaves_the_task_unmarked(
    benchmark: Benchmark,
    task: Task,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_text = Path.write_text

    def failing_on_the_question(path: Path, data: str, **kwargs: Any) -> int:
        """Write every file as usual but the question."""

        if path.name.startswith("question.json"):
            raise OSError("disk full")
        return write_text(path, data, **kwargs)

    monkeypatch.setattr(Path, "write_text", failing_on_the_question)

    with pytest.raises(OSError, match="disk full"):
        write_task(
            benchmark, tmp_path, BATCH_SEED, TaskPlace(SIMPLEST, 1), task, ()
        )

    # Unmarked, so a resume builds it again.
    assert ".build.done" not in {path.name for path in tmp_path.rglob("*")}


def test_a_failing_graph_serialization_stops_the_batch_naming_its_task(
    benchmark: Benchmark, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing(*_: object) -> object:
        """Graph serialization, raising as a session with no date makes it."""

        raise ValueError("session 3 has no date")

    monkeypatch.setattr("mbench.saved_task.graph_twin", failing)

    with pytest.raises(TaskFailedError) as raised:
        write_batch(
            benchmark, BatchParameters(BATCH_SEED, (SIMPLEST,), 2), tmp_path
        )

    assert raised.value.place == TaskPlace(SIMPLEST, 0)
    assert "ValueError: session 3 has no date" in str(raised.value)
    task = tmp_path / "tasks" / "8-1-latest-0-answerable-0" / "0"
    # Written after the task file and before the marker.
    assert (task / "task.json").is_file()
    assert not (task / "graph.jsonl").exists()
    assert not (task / ".build.done").exists()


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

    for (cell, index), count in draws.items():
        report = _report(batch, cell, index)
        assert list(report) == ["draws", "regeneration"]
        assert len(report["draws"]) == count
        for draw in report["draws"]:
            assert list(draw) == ["generation", "construction"]
            assert list(draw["generation"])[:2] == ["key", "sessions"]
            assert list(draw["construction"])[:2] == ["candidates", "refusals"]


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
        construction=refusing_first_draws,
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


def test_a_task_written_at_another_cells_place_is_refused(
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
            record.stage.value,
            record.level.value,
            type(record.reason).__name__,
            record.reason.value,
            record.outcome.value,
            record.changes_content,
        )
        for record in records
    ]


def test_a_tasks_report_holds_its_regeneration_records_in_the_order_logged(
    benchmark: Benchmark, batch: Path
) -> None:
    logged = RegenerationLog[Any]()
    build_task(
        benchmark,
        task_parameters(BATCH_SEED, REFUSED, 0),
        logged,
        construction=refusing_one_cell,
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
    ] == _reason_forms(logged.records)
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


def test_the_regeneration_log_reads_back_equal_to_one_built_in_memory(
    benchmark: Benchmark, batch: Path
) -> None:
    _, built = build_batch(
        benchmark,
        BatchParameters(BATCH_SEED, (SIMPLEST, REFUSED), 2),
        construction=refusing_one_cell,
    )
    places = {
        task_parameters(BATCH_SEED, cell, index): TaskPlace(cell, index)
        for cell in (SIMPLEST, REFUSED)
        for index in range(2)
    }

    read = read_regeneration_log(batch).records

    # Each redrawing task drew the committed config's cap of 5.
    assert [record.reason for record in read].count(
        RedrawReason.NO_CANDIDATE_LEFT
    ) == 8
    assert read == tuple(
        RegenerationRecord(
            task=places[record.task],
            stage=record.stage,
            level=record.level,
            reason=record.reason,
            outcome=record.outcome,
            changes_content=record.changes_content,
        )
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
        construction=_retrying(*_SHARING_A_VALUE),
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
        Stage.CHALLENGE_CONSTRUCTION,
        Level.SESSION,
        _Colour.RED,
        Outcome.FAILED,
        changes_content=True,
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
        construction=_retrying(*retries),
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


# A cell that builds after SIMPLEST, so a batch of the two has a third task.
TWO_VERSIONS = Cell(num_sessions=8, spec=replace(SIMPLEST.spec, versions=2))


@dataclass(frozen=True)
class Stopped:
    """A batch stopped by a task that raised, and what it built."""

    out: Path
    error: TaskFailedError
    # The task seeds construction was called with, the first of each kept.
    built: tuple[int, ...]


@pytest.fixture(scope="module")
def stopped(
    benchmark: Benchmark, tmp_path_factory: pytest.TempPathFactory
) -> Stopped:
    """A batch of two cells, two tasks each, stopped on its third task."""

    out = tmp_path_factory.mktemp("stopped")
    built: list[int] = []

    def failing_on_the_third(
        base: Log,
        pack: LoadedPack,
        config: BenchmarkConfig,
        spec: ChallengeSpec,
        task_seed: int,
    ) -> Challenge | NoCandidateLeft:
        """Construction, failing on the batch's third task."""

        # Counted by task, since a task may call construction once a draw.
        if task_seed not in built:
            built.append(task_seed)
        if len(built) == 3:
            raise RuntimeError("construction failed")

        return construct_challenge(base, pack, config, spec, task_seed)

    with pytest.raises(TaskFailedError) as raised:
        write_batch(
            benchmark,
            BatchParameters(BATCH_SEED, (SIMPLEST, TWO_VERSIONS), 2),
            out,
            construction=failing_on_the_third,
        )

    return Stopped(out, raised.value, tuple(built))


def test_a_task_that_raises_stops_the_batch_naming_its_cell_and_index(
    stopped: Stopped,
) -> None:
    assert stopped.error.place == TaskPlace(TWO_VERSIONS, 0)
    assert "8-2-latest-0-answerable-0" in str(stopped.error)
    assert "index 0" in str(stopped.error)
    assert "RuntimeError: construction failed" in str(stopped.error)
    assert isinstance(stopped.error.__cause__, RuntimeError)


def test_the_tasks_before_a_failed_one_read_back_whole(
    benchmark: Benchmark, stopped: Stopped
) -> None:
    for index in range(2):
        saved = read_task(benchmark, stopped.out, TaskPlace(SIMPLEST, index))
        assert isinstance(saved, SavedTask)

    listing = list_batch(benchmark, stopped.out)
    assert not listing.complete
    assert listing.tasks == (
        ListedTask(TaskPlace(SIMPLEST, 0), filled=True),
        ListedTask(TaskPlace(SIMPLEST, 1), filled=True),
    )
    assert not (stopped.out / "batch.json").exists()
    assert not (stopped.out / "reports" / "regeneration_log.jsonl").exists()


def test_no_task_after_a_failed_one_is_built(stopped: Stopped) -> None:
    assert len(stopped.built) == 3


def test_a_temporary_task_file_is_neither_listed_nor_read(
    benchmark: Benchmark, stopped: Stopped, tmp_path: Path
) -> None:
    # A copy, so the module's stopped batch stays as the batch left it.
    copy = tmp_path / "batch"
    shutil.copytree(stopped.out, copy)
    # What a task interrupted while its file was written leaves: a whole
    # document under the temporary name only.
    whole = copy / "tasks" / "8-1-latest-0-answerable-0" / "0" / "task.json"
    failed = copy / "tasks" / "8-2-latest-0-answerable-0" / "0"
    failed.mkdir(parents=True)
    shutil.copy(whole, failed / "task.json.tmp")

    listing = list_batch(benchmark, copy)

    assert [(task.place.cell, task.place.index) for task in listing.tasks] == [
        (SIMPLEST, 0),
        (SIMPLEST, 1),
    ]
    with pytest.raises(SavedTaskError, match=r"0/task\.json: No such file"):
        read_task(benchmark, copy, TaskPlace(TWO_VERSIONS, 0))


def test_a_task_without_its_build_marker_is_not_listed(
    benchmark: Benchmark, stopped: Stopped, tmp_path: Path
) -> None:
    # A copy, so the module's stopped batch stays as the batch left it.
    copy = tmp_path / "batch"
    shutil.copytree(stopped.out, copy)
    # What a task stopped between its task file and its marker leaves.
    (
        copy / "tasks" / "8-1-latest-0-answerable-0" / "1" / ".build.done"
    ).unlink()

    listing = list_batch(benchmark, copy)

    assert listing.tasks == (ListedTask(TaskPlace(SIMPLEST, 0), filled=True),)


@dataclass(frozen=True)
class Resumed:
    """A stopped batch resumed with the real construction, and what it built."""

    out: Path
    # Whether the resume found the batch complete already.
    complete_already: bool
    # The task seeds construction was called with, the first of each kept.
    built: tuple[int, ...]


def _recording(built: list[int]) -> ChallengeConstruction:
    """The real construction, recording the task seed of each task it builds."""

    def construction(
        base: Log,
        pack: LoadedPack,
        config: BenchmarkConfig,
        spec: ChallengeSpec,
        task_seed: int,
    ) -> Challenge | NoCandidateLeft:
        """The real construction, after noting the task."""

        if task_seed not in built:
            built.append(task_seed)

        return construct_challenge(base, pack, config, spec, task_seed)

    return construction


@pytest.fixture(scope="module")
def resumed(
    stopped: Stopped,
    benchmark: Benchmark,
    tmp_path_factory: pytest.TempPathFactory,
) -> Resumed:
    """The stopped batch, its second task without its marker, resumed."""

    out = tmp_path_factory.mktemp("resumed") / "batch"
    shutil.copytree(stopped.out, out)
    # A task stopped between its task file and its marker, with a graph twin
    # and a question the resume writes over.
    stopped_task = out / "tasks" / "8-1-latest-0-answerable-0" / "1"
    (stopped_task / ".build.done").unlink()
    (stopped_task / "graph.jsonl").write_text('{"id": "S-01"}\n')
    (stopped_task / "question.json").write_text('{"question": "?"}\n')
    # A temporary file no task of the resume writes again, so only the
    # resume's clearing removes it.
    finished = out / "tasks" / "8-1-latest-0-answerable-0" / "0"
    (finished / "task.json.tmp").write_text('{"metadata": ')
    (finished / "graph.jsonl.tmp").write_text('{"id": ')
    (finished / "question.json.tmp").write_text('{"question": ')
    (finished / ".build.done.tmp").write_text("")
    # A file of the user's that shares the temporary suffix, which stays.
    (out / "notes.tmp").write_text("mine")
    built: list[int] = []

    complete_already = write_batch(
        benchmark,
        BatchParameters(BATCH_SEED, (SIMPLEST, TWO_VERSIONS), 2),
        out,
        construction=_recording(built),
        resume=True,
    )

    return Resumed(out, complete_already, tuple(built))


def test_a_resumed_batch_equals_one_built_in_one_go(
    benchmark: Benchmark, resumed: Resumed, tmp_path: Path
) -> None:
    whole = tmp_path / "whole"
    write_batch(
        benchmark,
        BatchParameters(BATCH_SEED, (SIMPLEST, TWO_VERSIONS), 2),
        whole,
    )

    assert not resumed.complete_already
    # Every file, so the leftover temporary file is gone too.
    assert files(resumed.out) == {**files(whole), "notes.tmp": b"mine"}
    assert len(files(whole)) == 22


def test_a_resume_builds_only_the_tasks_without_a_build_marker(
    resumed: Resumed,
) -> None:
    # The first task is skipped; the second had its task file, not its marker.
    # The task seeds of the first cell's second task and the second cell's
    # two.
    assert resumed.built == (
        15775953905259311380,
        7536093356517306869,
        16225576371060592486,
    )


@pytest.mark.parametrize(
    ("cells", "tasks_per_cell", "seed", "differs"),
    [
        (
            [SIMPLEST, TWO_VERSIONS],
            2,
            8,
            "its seed is 7, not 8",
        ),
        (
            [SIMPLEST],
            2,
            BATCH_SEED,
            "its cells are 8-1-latest-0-answerable-0,"
            " 8-2-latest-0-answerable-0, not 8-1-latest-0-answerable-0",
        ),
        (
            [SIMPLEST, TWO_VERSIONS],
            3,
            BATCH_SEED,
            "its tasks per cell are 2, not 3",
        ),
        (
            [TWO_VERSIONS, SIMPLEST],
            1,
            9,
            "its seed is 7, not 9; its cells are 8-1-latest-0-answerable-0,"
            " 8-2-latest-0-answerable-0, not 8-2-latest-0-answerable-0,"
            " 8-1-latest-0-answerable-0; its tasks per cell are 2, not 1",
        ),
    ],
    ids=["seed", "cells", "tasks", "all"],
)
def test_a_resume_of_another_batch_is_refused_saying_what_differs(
    benchmark: Benchmark,
    stopped: Stopped,
    tmp_path: Path,
    cells: list[Cell],
    tasks_per_cell: int,
    seed: int,
    differs: str,
) -> None:
    out = tmp_path / "batch"
    shutil.copytree(stopped.out, out)
    (out / "reports" / "left.json.tmp").write_text("{")
    before = files(out)

    with pytest.raises(BatchRefusedError) as raised:
        write_batch(
            benchmark,
            BatchParameters(seed, tuple(cells), tasks_per_cell),
            out,
            construction=_never_built,
            resume=True,
        )

    assert str(raised.value) == f"{out}: holds another batch: {differs}"
    assert files(out) == before


@pytest.mark.parametrize("contents", [None, [], ["notes.txt"], ["tasks/"]])
def test_a_resume_of_a_directory_with_no_batch_is_refused(
    benchmark: Benchmark, tmp_path: Path, contents: list[str] | None
) -> None:
    out = tmp_path / "out"
    if contents is not None:
        out.mkdir()
        for name in contents:
            _holding(out, name)
    before = sorted(tmp_path.rglob("*"))

    with pytest.raises(
        BatchRefusedError, match=f"{out}: holds no batch to resume"
    ):
        write_batch(
            benchmark,
            BatchParameters(BATCH_SEED, (SIMPLEST,), 1),
            out,
            construction=_never_built,
            resume=True,
        )

    assert sorted(tmp_path.rglob("*")) == before


def test_a_resume_of_a_batch_file_that_is_not_json_is_refused_by_name(
    benchmark: Benchmark, stopped: Stopped, tmp_path: Path
) -> None:
    out = tmp_path / "batch"
    shutil.copytree(stopped.out, out)
    (out / "batch.partial.json").write_text("{")
    (out / "reports" / "left.json.tmp").write_text("{")
    before = files(out)

    with pytest.raises(SavedTaskError, match=r"batch\.partial\.json: not JSON"):
        write_batch(
            benchmark,
            BatchParameters(BATCH_SEED, (SIMPLEST, TWO_VERSIONS), 2),
            out,
            construction=_never_built,
            resume=True,
        )

    assert files(out) == before


def test_a_resume_of_a_complete_batch_changes_nothing_and_says_so(
    benchmark: Benchmark, batch: Path
) -> None:
    before = files(batch)

    complete_already = write_batch(
        benchmark,
        BatchParameters(BATCH_SEED, (SIMPLEST, REFUSED), 2),
        batch,
        construction=_never_built,
        resume=True,
    )

    assert complete_already
    assert files(batch) == before


# Cells of every status, one dated through a hop with lures, so the tasks
# fill every field and log retries for the regeneration log; the first task
# of the conflicting cell and the absent one each redraw.
SEVERAL_CELLS = (SIMPLEST, DATED_HOP_LURES, CONFLICTING[0], ABSENT[0])

# A cell no tier mix of the committed config splits, so its every task
# raises as its backbone is drawn, in a worker as in one process.
UNSPLIT = Cell(num_sessions=10, spec=SIMPLEST.spec)


@pytest.fixture(scope="module")
def in_one_job(
    benchmark: Benchmark, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """A batch of several cells, one task each, built in one job."""

    out = tmp_path_factory.mktemp("one_job") / "batch"
    write_batch(benchmark, BatchParameters(BATCH_SEED, SEVERAL_CELLS, 1), out)

    return out


@pytest.fixture(scope="module")
def in_four_jobs(
    benchmark: Benchmark, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """The same batch, built in four jobs."""

    out = tmp_path_factory.mktemp("four_jobs") / "batch"
    write_batch(
        benchmark, BatchParameters(BATCH_SEED, SEVERAL_CELLS, 1), out, jobs=4
    )

    return out


def test_a_batch_built_in_one_job_or_four_is_the_same_bytes(
    in_one_job: Path, in_four_jobs: Path
) -> None:
    assert files(in_four_jobs) == files(in_one_job)
    # Every task, its graph twin, its question, its marker and its report,
    # the regeneration log and the batch file.
    assert len(files(in_one_job)) == 22


def test_a_batch_built_in_several_jobs_reads_back_equal_to_one_in_memory(
    benchmark: Benchmark, in_four_jobs: Path
) -> None:
    built, regeneration_log = build_batch(
        benchmark, BatchParameters(BATCH_SEED, SEVERAL_CELLS, 1)
    )

    for task in map(_built, built):
        saved = _filled(
            read_task(
                benchmark, in_four_jobs, TaskPlace(task.parameters.cell, 0)
            )
        )
        assert saved.metadata.full_rebuild.parameters == task.parameters
        assert saved.target_spec == task.challenge.target_spec
        assert saved.evaluation_key == task.challenge.evaluation_key
    read = read_regeneration_log(in_four_jobs).records
    assert [(record.task.cell, record.reason) for record in read] == [
        (record.task.cell, record.reason) for record in regeneration_log.records
    ]
    assert list_batch(benchmark, in_four_jobs).complete


@dataclass(frozen=True)
class StoppedInJobs:
    """A batch built in two jobs and stopped by a task that raised."""

    out: Path
    error: TaskFailedError


@pytest.fixture(scope="module")
def stopped_in_jobs(
    benchmark: Benchmark, tmp_path_factory: pytest.TempPathFactory
) -> StoppedInJobs:
    """A batch of a good cell, the unsplit one and another, in two jobs."""

    out = tmp_path_factory.mktemp("stopped_in_jobs") / "batch"

    with pytest.raises(TaskFailedError) as raised:
        write_batch(
            benchmark,
            BatchParameters(BATCH_SEED, (SIMPLEST, UNSPLIT, TWO_VERSIONS), 2),
            out,
            jobs=2,
        )

    return StoppedInJobs(out, raised.value)


def test_a_saved_question_is_the_one_formulated_from_the_task_read_back(
    benchmark: Benchmark, in_four_jobs: Path
) -> None:
    # A latest, a dated, a conflicting and an absent task, in the batch's
    # order.
    cells = (
        "8-1-latest-0-answerable-0",
        "8-4-dated-2-answerable-1",
        "8-1-latest-0-conflicting-0",
        "8-4-dated-2-absent-1",
    )
    places = BatchParameters(BATCH_SEED, SEVERAL_CELLS, 1).tasks()

    for (place, _), cell in zip(places, cells, strict=True):
        saved = _filled(read_task(benchmark, in_four_jobs, place))
        formulated = formulate(saved.target_spec, benchmark.pack)
        asked = saved.evaluation_key.asked
        path = in_four_jobs / "tasks" / cell / "0" / "question.json"

        assert json.loads(path.read_text()) == {
            "question": formulated.question,
            "asked": {"type": asked.type, "relation": asked.relation},
        }


def test_a_task_failing_in_a_job_stops_the_batch_naming_it(
    stopped_in_jobs: StoppedInJobs,
) -> None:
    # The first in the batch's order of the tasks that failed.
    assert stopped_in_jobs.error.place == TaskPlace(UNSPLIT, 0)
    assert str(stopped_in_jobs.error).startswith(
        "task 10-1-latest-0-answerable-0 index 0: ValueError: num_sessions 10"
    )


def test_the_tasks_running_beside_a_failed_one_finish_whole(
    benchmark: Benchmark, stopped_in_jobs: StoppedInJobs
) -> None:
    out = stopped_in_jobs.out

    # Both run before the unsplit cell's, and each finishes, whichever was
    # still running when it failed; no temporary file is left.
    for index in range(2):
        assert isinstance(
            read_task(benchmark, out, TaskPlace(SIMPLEST, index)), SavedTask
        )
    assert not [path for path in out.rglob("*.tmp")]
    assert not (out / "batch.json").exists()


def test_no_task_starts_after_one_fails_in_a_job(
    stopped_in_jobs: StoppedInJobs,
) -> None:
    # A job is freed by the good cell's tasks only for the unsplit cell's,
    # and the first of those to fail stops the batch, so the cell after it
    # never starts, however the two jobs' tasks interleave.
    for tree in ("tasks", "reports"):
        after = stopped_in_jobs.out / tree / "8-2-latest-0-answerable-0"
        assert not after.exists()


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
        build_task(
            benchmark,
            task_parameters(BATCH_SEED, *EFFECTIVE_DATE_ASKED),
            RegenerationLog(),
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
