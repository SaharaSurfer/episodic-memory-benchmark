import datetime
import json
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from decimal import Decimal
from enum import StrEnum, auto
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from mbench.challenge.construction import (
    Challenge,
    DecoyFailure,
    NoCandidateLeft,
    PlacementRefusal,
    Provenance,
    construct_challenge,
)
from mbench.challenge.cue import CueForm
from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.config import BenchmarkConfig, Cell
from mbench.core.records.ids import NodeId
from mbench.core.records.log import Log
from mbench.core.regeneration_log import (
    Level,
    Outcome,
    RegenerationLog,
    RegenerationRecord,
    Retry,
    Stage,
)
from mbench.core.values.contested import Contested
from mbench.core.values.day_offset import DayOffset
from mbench.core.values.protocol import ValueClass
from mbench.packs.finance import values as finance
from mbench.packs.finance.values import LastFour, MonetaryAmount
from mbench.packs.spec import Direction, LoadedPack
from mbench.saved_task import (
    BatchRefusedError,
    ListedTask,
    SavedTask,
    SavedTaskError,
    TaskFailedError,
    TaskPlace,
    UnfilledSavedTask,
    contested_form,
    contested_of,
    json_form,
    list_batch,
    read_regeneration_log,
    read_task,
    value_form,
    value_of,
    write_batch,
    write_task,
)
from mbench.startup import COMMITTED_CONFIG, Benchmark, load_benchmark
from mbench.task import task_on, task_parameters
from mbench.task_builder import (
    ChallengeConstruction,
    RedrawReason,
    Task,
    UnfilledTask,
    build_batch,
    build_task,
)
from tests.directory import files
from tests.testpack import values as testpack
from tests.testpack.pack import LOADED_PACK as TEST_PACK
from tests.valuegate.pack import LOADED_PACK as VALUE_GATE_PACK
from tests.valuegate.pack import WickLength

BATCH_SEED = 7

# The simplest cell: one version, asked with no time, no lures, no hop.
SIMPLEST = Cell(
    num_sessions=8,
    spec=ChallengeSpec(
        versions=1,
        mode=Mode.LATEST,
        lures=0,
        status=Status.ANSWERABLE,
        hops=0,
    ),
)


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
    task: Task, tmp_path: Path
) -> None:
    write_task(tmp_path, BATCH_SEED, 1, task, ())

    assert (
        tmp_path / "tasks" / "8-1-latest-0-answerable-0" / "1" / "task.json"
    ).is_file()


def test_a_saved_task_holds_its_metadata_target_spec_and_key(
    task: Task, tmp_path: Path
) -> None:
    path = write_task(tmp_path, BATCH_SEED, 1, task, ())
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
    write_task(tmp_path, BATCH_SEED, 1, task, ())

    saved = _filled(read_task(benchmark, tmp_path, SIMPLEST, 1))

    assert saved.metadata.parameters == task.parameters
    assert saved.target_spec == task.challenge.target_spec
    assert saved.evaluation_key == task.challenge.evaluation_key
    assert saved.evaluation_key.gold == MonetaryAmount(Decimal("0.00"))


def test_a_mapping_keyed_by_other_than_id_is_written_as_pairs(
    task: Task, tmp_path: Path
) -> None:
    path = write_task(tmp_path, BATCH_SEED, 1, task, ())
    anchor = json.loads(path.read_text())["target_spec"]["selector"]["anchor"]

    assert anchor["values"] == [
        ["kind", {"class": "deposit_kind", "payload": "checking"}],
        ["lastFour", {"class": "last_four", "payload": "9552"}],
    ]


def test_a_saved_task_rebuilds_in_one_draw_on_the_seed_it_ended_on(
    benchmark: Benchmark, tmp_path: Path
) -> None:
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

    parameters = task_parameters(BATCH_SEED, SIMPLEST, 0)
    redrawn = _built(
        build_task(
            benchmark,
            parameters,
            RegenerationLog(),
            construction=refusing_the_first,
        )
    )
    write_task(tmp_path, BATCH_SEED, 0, redrawn, ())

    metadata = read_task(benchmark, tmp_path, SIMPLEST, 0).metadata
    assert metadata.ended_on_scenario_seed is not None
    rebuilt = _built(
        build_task(
            benchmark,
            task_on(
                SIMPLEST, metadata.ended_on_scenario_seed, metadata.task_seed
            ),
            RegenerationLog(),
            draws=1,
        )
    )

    assert metadata.backbone_draws == 2
    assert metadata.ended_on_scenario_seed != parameters.key.seed
    assert rebuilt.challenge.evaluation_key == redrawn.challenge.evaluation_key


@pytest.mark.parametrize(
    ("value", "form"),
    [
        (
            MonetaryAmount(Decimal("26.40")),
            {"class": "monetary_amount", "payload": "26.40"},
        ),
        (LastFour("0471"), {"class": "last_four", "payload": "0471"}),
    ],
)
def test_a_value_is_written_as_its_class_tag_and_payload_string(
    benchmark: Benchmark, value: ValueClass, form: dict[str, str]
) -> None:
    assert value_form(value) == form
    assert value_of(form, benchmark.pack.value_classes) == value


def test_a_value_is_read_through_the_loaded_packs_class_of_its_tag(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    assert isinstance(task.challenge.evaluation_key.gold, MonetaryAmount)
    write_task(tmp_path, BATCH_SEED, 1, task, ())
    # A pack whose class of the gold's tag is another than the one written.
    classes = {**benchmark.pack.value_classes, "monetary_amount": _StandIn}
    pack = cast(LoadedPack, SimpleNamespace(value_classes=classes))

    saved = _filled(
        read_task(replace(benchmark, pack=pack), tmp_path, SIMPLEST, 1)
    )

    assert isinstance(saved.evaluation_key.gold, _StandIn)


def test_a_task_written_twice_gives_the_same_bytes(
    task: Task, tmp_path: Path
) -> None:
    first = write_task(tmp_path / "first", BATCH_SEED, 1, task, ()).read_bytes()
    second = write_task(
        tmp_path / "second", BATCH_SEED, 1, task, ()
    ).read_bytes()

    assert first == second
    assert first.endswith(b"}\n")
    assert str(tmp_path).encode() not in first


def test_a_writer_failing_part_way_leaves_no_task_file(
    task: Task, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def half_then_fail(path: Path, data: str, **_: object) -> int:
        """Write half the text, as a full disk would, then fail."""

        with path.open("w") as file:
            file.write(data[: len(data) // 2])
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", half_then_fail)

    with pytest.raises(OSError, match="disk full"):
        write_task(tmp_path, BATCH_SEED, 1, task, ())

    assert list(tmp_path.rglob("task.json")) == []


class _StandIn:
    """A class a pack's table could give a tag instead of the written one."""

    def __init__(self, payload: str) -> None:
        """Keep the payload."""

        self.payload = payload

    def is_valid(self) -> bool:
        """Any payload, as the reader asks of every value."""

        return True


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


def _written(dated: dict[CueForm, Task], form: CueForm, batch: Path) -> Path:
    """The file the task of the cue form is written to in the batch."""

    _, index = CUE_FORMS[form]

    return write_task(batch, BATCH_SEED, index, dated[form], ())


def _read(benchmark: Benchmark, form: CueForm, batch: Path) -> SavedTask:
    """The task of the cue form, as read back from the batch."""

    return _filled(read_task(benchmark, batch, *CUE_FORMS[form]))


@pytest.mark.parametrize("form", CueForm)
def test_a_dated_task_reads_back_equal_with_each_cue_form(
    benchmark: Benchmark,
    dated: dict[CueForm, Task],
    form: CueForm,
    tmp_path: Path,
) -> None:
    challenge = dated[form].challenge
    _written(dated, form, tmp_path)

    saved = _read(benchmark, form, tmp_path)

    assert challenge.target_spec.cue is not None
    assert challenge.target_spec.cue.form is form
    assert saved.target_spec == challenge.target_spec
    assert saved.evaluation_key == challenge.evaluation_key
    assert saved.target_spec.cue is not None
    assert type(saved.target_spec.cue.date) is datetime.date


def test_a_cues_date_is_written_iso(
    dated: dict[CueForm, Task], tmp_path: Path
) -> None:
    path = _written(dated, CueForm.COARSE, tmp_path)

    cue = json.loads(path.read_text())["target_spec"]["cue"]

    assert cue == {"form": "coarse", "date": "2022-05-01", "event": None}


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


def test_a_backward_hop_reads_back_backward(
    benchmark: Benchmark, dated: dict[CueForm, Task], tmp_path: Path
) -> None:
    # The finance pack's hops walk their links forward, so the backward
    # direction is written into the file by hand.
    path = _written(dated, CueForm.EVENT_OWN, tmp_path)
    document = json.loads(path.read_text())
    hop = document["target_spec"]["selector"]["path"][0]
    assert hop["direction"] == "forward"
    hop["direction"] = "backward"
    path.write_text(json.dumps(document))

    saved = _read(benchmark, CueForm.EVENT_OWN, tmp_path)

    assert saved.target_spec.selector.path[0].direction is Direction.BACKWARD


def test_a_date_in_another_iso_spelling_is_refused(
    benchmark: Benchmark, dated: dict[CueForm, Task], tmp_path: Path
) -> None:
    path = _written(dated, CueForm.EVENT_OWN, tmp_path)
    document = json.loads(path.read_text())
    assert document["target_spec"]["cue"]["date"] == "2024-11-03"
    document["target_spec"]["cue"]["date"] = "20241103"
    path.write_text(json.dumps(document))

    with pytest.raises(
        SavedTaskError, match=r"task\.json: target_spec\.cue\.date"
    ):
        _read(benchmark, CueForm.EVENT_OWN, tmp_path)


# A conflicting task's gold is two amounts whose payloads sort as strings
# ("12.00" before "5.00"), not as numbers.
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


def test_a_conflicting_tasks_gold_is_written_in_order_and_read_as_a_set(
    benchmark: Benchmark, conflicting: Task, tmp_path: Path
) -> None:
    key = conflicting.challenge.evaluation_key
    path = write_task(tmp_path, BATCH_SEED, CONFLICTING[1], conflicting, ())

    gold = json.loads(path.read_text())["evaluation_key"]["gold"]
    saved = _filled(read_task(benchmark, tmp_path, *CONFLICTING))

    assert gold == [
        {"class": "monetary_amount", "payload": "12.00"},
        {"class": "monetary_amount", "payload": "5.00"},
    ]
    assert saved.target_spec == conflicting.challenge.target_spec
    assert saved.evaluation_key == key
    assert type(saved.evaluation_key.gold) is frozenset


def test_a_set_of_values_is_ordered_by_class_tag_then_payload(
    benchmark: Benchmark, conflicting: Task, tmp_path: Path
) -> None:
    # No task's gold mixes classes, so one is written into a task by hand.
    gold = frozenset(
        {
            MonetaryAmount(Decimal("5.00")),
            LastFour("0471"),
            MonetaryAmount(Decimal("12.00")),
        }
    )
    challenge = conflicting.challenge
    mixed = replace(
        conflicting,
        challenge=replace(
            challenge,
            evaluation_key=replace(challenge.evaluation_key, gold=gold),
        ),
    )
    path = write_task(tmp_path, BATCH_SEED, CONFLICTING[1], mixed, ())

    written = json.loads(path.read_text())["evaluation_key"]["gold"]
    saved = _filled(read_task(benchmark, tmp_path, *CONFLICTING))

    assert written == [
        {"class": "last_four", "payload": "0471"},
        {"class": "monetary_amount", "payload": "12.00"},
        {"class": "monetary_amount", "payload": "5.00"},
    ]
    assert saved.evaluation_key.gold == gold


def test_a_set_holding_one_value_twice_is_refused(
    benchmark: Benchmark, conflicting: Task, tmp_path: Path
) -> None:
    path = write_task(tmp_path, BATCH_SEED, CONFLICTING[1], conflicting, ())
    document = json.loads(path.read_text())
    gold = document["evaluation_key"]["gold"]
    gold[1] = gold[0]
    path.write_text(json.dumps(document))

    with pytest.raises(
        SavedTaskError, match=r"task\.json: evaluation_key\.gold"
    ):
        read_task(benchmark, tmp_path, *CONFLICTING)


def test_an_absent_task_reads_back_equal(
    benchmark: Benchmark, absent: Task, tmp_path: Path
) -> None:
    challenge = absent.challenge
    path = write_task(tmp_path, BATCH_SEED, ABSENT[1], absent, ())

    key = json.loads(path.read_text())["evaluation_key"]
    saved = _filled(read_task(benchmark, tmp_path, *ABSENT))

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
    absent: Task, dated: dict[CueForm, Task], tmp_path: Path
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
    absent_path = write_task(tmp_path, BATCH_SEED, ABSENT[1], absent, ())
    answerable_path = _written(dated, form, tmp_path)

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
        ".cue",
        ".cue.form",
        ".cue.date",
        ".cue.event",
        ".cue.event.entity",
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


def test_a_contested_is_written_as_its_tag_and_its_two_values(
    benchmark: Benchmark,
) -> None:
    # Stored as 5.00 then 12.00, the order a set would not keep.
    contested = Contested(
        MonetaryAmount(Decimal("5.00")), MonetaryAmount(Decimal("12.00"))
    )

    form = contested_form(contested)
    read = contested_of(form, benchmark.pack.value_classes)

    assert form == {
        "class": "contested",
        "a": {"class": "monetary_amount", "payload": "5.00"},
        "b": {"class": "monetary_amount", "payload": "12.00"},
    }
    assert read == contested
    assert (read.a, read.b) == (contested.a, contested.b)


def test_a_contested_form_is_no_value(benchmark: Benchmark) -> None:
    form = contested_form(Contested(LastFour("0471"), LastFour("0417")))

    with pytest.raises(SavedTaskError, match="contested"):
        value_of(form, benchmark.pack.value_classes)


# One valid value of every class each pack's relations use, and of the
# core's `DayOffset`, the classes its loaded pack gives by tag. Every class
# goes through the value form here, whether or not a built task reaches it.
FINANCE_VALUES = (
    finance.CardType("debit"),
    finance.CaseKind("dispute"),
    finance.CounterpartyName("Adams LLC"),
    finance.DayOfMonth(Decimal("15")),
    finance.DepositKind("savings"),
    finance.InterestRate(Decimal("4.20")),
    finance.LastFour("0042"),
    finance.LifecycleStatus("active"),
    finance.MonetaryAmount(Decimal("1200.50")),
    finance.ProductName("Basic Checking"),
    finance.ReferenceNumber("04213"),
    finance.TransactionKind("p2p"),
    DayOffset(Decimal("-3")),
)
TEST_PACK_VALUES = (
    testpack.CardType("credit"),
    testpack.CaseKind("fraud_report"),
    testpack.DepositKind("checking"),
    testpack.InterestRate(Decimal("0.10")),
    testpack.LastFour("0007"),
    testpack.LifecycleStatus("cancelled"),
    testpack.MonetaryAmount(Decimal("30.00")),
    testpack.ProductName("Everyday Savings"),
    testpack.ReferenceNumber("00213"),
    DayOffset(Decimal("12")),
)
VALUE_GATE_VALUES = (WickLength("short"), DayOffset(Decimal("0")))


# Per pack whose classes are covered, how its loaded pack is found and its
# values; the finance pack is the benchmark's.
PACKS: dict[
    str, tuple[Callable[[Benchmark], LoadedPack], tuple[ValueClass, ...]]
] = {
    "finance": (lambda benchmark: benchmark.pack, FINANCE_VALUES),
    "test": (lambda _: TEST_PACK, TEST_PACK_VALUES),
    "value gate": (lambda _: VALUE_GATE_PACK, VALUE_GATE_VALUES),
}


@pytest.mark.parametrize("pack", PACKS)
def test_every_class_of_a_pack_has_a_value_to_cover_it(
    benchmark: Benchmark, pack: str
) -> None:
    loaded_pack, values = PACKS[pack]
    loaded = loaded_pack(benchmark)

    assert sorted(type(value).tag for value in values) == sorted(
        loaded.value_classes
    )
    assert {type(value) for value in values} == set(
        loaded.value_classes.values()
    )
    assert all(value.is_valid() for value in values)


@pytest.mark.parametrize(
    ("pack", "value"),
    [(pack, value) for pack, (_, values) in PACKS.items() for value in values],
    ids=lambda each: each if isinstance(each, str) else type(each).__qualname__,
)
def test_every_value_class_reads_back_equal(
    benchmark: Benchmark, pack: str, value: ValueClass
) -> None:
    loaded = PACKS[pack][0](benchmark)

    read = value_of(
        json.loads(json.dumps(value_form(value))), loaded.value_classes
    )

    assert type(read) is type(value)
    assert read == value
    assert str(read.payload) == str(value.payload)  # type: ignore[attr-defined]


def _rewritten(path: Path, change: Callable[[dict[str, Any]], None]) -> None:
    """Rewrite the saved task's file with the change made to its JSON."""

    document = json.loads(path.read_text())
    change(document)
    path.write_text(json.dumps(document))


def _refused(benchmark: Benchmark, batch: Path, *names: str) -> None:
    """Reading the simplest cell's task of index 1 is refused, naming all."""

    with pytest.raises(SavedTaskError) as refusal:
        read_task(benchmark, batch, SIMPLEST, 1)

    for name in names:
        assert name in str(refusal.value)


def test_a_file_that_is_not_json_is_refused_by_name(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    path = write_task(tmp_path, BATCH_SEED, 1, task, ())
    path.write_text(path.read_text()[:-20])

    _refused(benchmark, tmp_path, f"{path}: not JSON")


def test_a_file_that_is_not_text_is_refused_by_name(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    path = write_task(tmp_path, BATCH_SEED, 1, task, ())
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
    path = write_task(tmp_path, BATCH_SEED, 1, task, ())
    _rewritten(path, lambda document: sits(document).pop(held))

    _refused(benchmark, tmp_path, f"{path}: {at}{held} is missing")


@pytest.mark.parametrize("at", OBJECTS)
def test_an_unknown_field_is_refused_by_file_and_field(
    benchmark: Benchmark, task: Task, tmp_path: Path, at: str
) -> None:
    sits, _ = OBJECTS[at]
    path = write_task(tmp_path, BATCH_SEED, 1, task, ())
    _rewritten(path, lambda document: sits(document).update(colour="blue"))

    _refused(benchmark, tmp_path, f"{path}: {at}colour is not a field")


@pytest.mark.parametrize("dropped", ["target_spec", "evaluation_key"])
def test_a_task_holding_only_one_of_spec_and_key_is_refused(
    benchmark: Benchmark, task: Task, tmp_path: Path, dropped: str
) -> None:
    # Only both absent marks an unfilled task.
    path = write_task(tmp_path, BATCH_SEED, 1, task, ())
    _rewritten(path, lambda document: document.pop(dropped))

    _refused(benchmark, tmp_path, f"{path}: {dropped} is missing")


def test_a_file_whose_top_level_is_no_object_is_refused_by_name(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    path = write_task(tmp_path, BATCH_SEED, 1, task, ())
    path.write_text("[]")

    _refused(benchmark, tmp_path, f"{path}: needs an object, not []")


def test_a_value_of_an_unknown_class_tag_is_refused_by_the_tag(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    path = write_task(tmp_path, BATCH_SEED, 1, task, ())
    _rewritten(
        path,
        lambda document: document["evaluation_key"]["gold"].update(
            {"class": "shoe_size"}
        ),
    )

    _refused(
        benchmark,
        tmp_path,
        f"{path}: evaluation_key.gold",
        "no value class of tag 'shoe_size'",
    )


@pytest.mark.parametrize(
    "payload",
    [
        # Not a decimal at all.
        "twelve",
        # A decimal, but an amount is never negative.
        "-1.00",
        # A decimal, but not to two places.
        "1.005",
        # A valid amount, spelled other than it is written.
        " 1.00",
        "100E-2",
    ],
)
def test_a_payload_its_class_finds_invalid_is_refused(
    benchmark: Benchmark, task: Task, tmp_path: Path, payload: str
) -> None:
    path = write_task(tmp_path, BATCH_SEED, 1, task, ())
    _rewritten(
        path,
        lambda document: document["evaluation_key"]["gold"].update(
            payload=payload
        ),
    )

    _refused(
        benchmark,
        tmp_path,
        f"{path}: evaluation_key.gold",
        f"no valid monetary_amount: {payload!r}",
    )


def test_a_record_its_class_finds_invalid_is_refused(
    benchmark: Benchmark, dated: dict[CueForm, Task], tmp_path: Path
) -> None:
    # An event form of cue names an event.
    path = _written(dated, CueForm.EVENT_OWN, tmp_path)
    _rewritten(
        path, lambda document: document["target_spec"]["cue"].update(event=None)
    )

    with pytest.raises(
        SavedTaskError, match=r"task\.json: target_spec\.cue is no DatedCue"
    ):
        _read(benchmark, CueForm.EVENT_OWN, tmp_path)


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
    unfilled: UnfilledTask, tmp_path: Path
) -> None:
    path = write_task(tmp_path, BATCH_SEED, 1, unfilled, ())

    assert list(json.loads(path.read_text())) == ["metadata"]


def test_an_unfilled_task_ended_on_no_seed_and_drew_the_cap(
    unfilled: UnfilledTask, tmp_path: Path
) -> None:
    path = write_task(tmp_path, BATCH_SEED, 1, unfilled, ())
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
    write_task(tmp_path, BATCH_SEED, 1, unfilled, ())

    saved = read_task(benchmark, tmp_path, SIMPLEST, 1)

    assert isinstance(saved, UnfilledSavedTask)
    assert saved.metadata.parameters == unfilled.parameters
    assert saved.metadata.ended_on_scenario_seed is None
    assert [field.name for field in fields(saved)] == ["metadata"]


def test_a_filled_task_ended_on_no_seed_is_refused(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    path = write_task(tmp_path, BATCH_SEED, 1, task, ())
    _rewritten(
        path,
        lambda document: document["metadata"].update(
            ended_on_scenario_seed=None
        ),
    )

    _refused(
        benchmark,
        tmp_path,
        f"{path}: metadata.ended_on_scenario_seed needs an int",
    )


def test_an_unfilled_task_ended_on_a_seed_is_refused(
    benchmark: Benchmark, unfilled: UnfilledTask, tmp_path: Path
) -> None:
    path = write_task(tmp_path, BATCH_SEED, 1, unfilled, ())
    _rewritten(
        path,
        lambda document: document["metadata"].update(ended_on_scenario_seed=3),
    )

    _refused(
        benchmark,
        tmp_path,
        f"{path}: metadata.ended_on_scenario_seed needs null",
    )


# A cell whose tasks no backbone takes in the batch tests.
REFUSED = Cell(num_sessions=8, spec=replace(SIMPLEST.spec, versions=2))


def _refusing_one_cell(
    base: Log,
    pack: LoadedPack,
    config: BenchmarkConfig,
    spec: ChallengeSpec,
    task_seed: int,
) -> Challenge | NoCandidateLeft:
    """Construction, finding no candidate for the refused cell only."""

    outcome = construct_challenge(base, pack, config, spec, task_seed)
    if spec == REFUSED.spec:
        return NoCandidateLeft(outcome.report)

    return outcome


def _write_mixed_batch(benchmark: Benchmark, out: Path) -> None:
    """Write a batch of a filled cell and an unfilled one, two tasks each."""

    write_batch(
        benchmark,
        [SIMPLEST, REFUSED],
        2,
        BATCH_SEED,
        out,
        construction=_refusing_one_cell,
    )


@pytest.fixture(scope="module")
def batch(
    benchmark: Benchmark, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """A written batch of a filled cell and an unfilled one, two tasks each."""

    out = tmp_path_factory.mktemp("batch") / "out"
    _write_mixed_batch(benchmark, out)

    return out


def test_a_written_batch_reads_back_equal_to_one_built_in_memory(
    benchmark: Benchmark, batch: Path
) -> None:
    built, _ = build_batch(
        benchmark,
        [SIMPLEST, REFUSED],
        2,
        BATCH_SEED,
        construction=_refusing_one_cell,
    )
    places = [(SIMPLEST, 0), (SIMPLEST, 1), (REFUSED, 0), (REFUSED, 1)]

    assert [isinstance(task, Task) for task in built] == [
        True,
        True,
        False,
        False,
    ]
    for (cell, index), task in zip(places, built, strict=True):
        saved = read_task(benchmark, batch, cell, index)
        assert saved.metadata.parameters == task.parameters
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
        benchmark, [SIMPLEST], 2, BATCH_SEED, tmp_path, construction=watching
    )

    assert markers == [(True, False), (True, False)]
    assert (tmp_path / "batch.json").is_file()
    assert not (tmp_path / "batch.partial.json").exists()


def test_a_listing_gives_every_task_and_says_the_batch_is_complete(
    benchmark: Benchmark, batch: Path
) -> None:
    listing = list_batch(benchmark, batch)

    assert listing.complete
    assert listing.batch_seed == 7
    assert listing.tasks == (
        ListedTask(SIMPLEST, 0, filled=True),
        ListedTask(SIMPLEST, 1, filled=True),
        ListedTask(REFUSED, 0, filled=False),
        ListedTask(REFUSED, 1, filled=False),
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
        ListedTask(REFUSED, 0, filled=False),
        ListedTask(REFUSED, 1, filled=False),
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
            [SIMPLEST],
            1,
            BATCH_SEED,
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
            benchmark, [SIMPLEST], 1, BATCH_SEED, out, construction=_never_built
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
    write_batch(benchmark, [SIMPLEST], 0, BATCH_SEED, out)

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
    _write_mixed_batch(benchmark, again)

    assert files(again) == files(batch)
    assert sorted(files(batch)) == [
        "batch.json",
        "reports/8-1-latest-0-answerable-0/0.json",
        "reports/8-1-latest-0-answerable-0/1.json",
        "reports/8-2-latest-0-answerable-0/0.json",
        "reports/8-2-latest-0-answerable-0/1.json",
        "reports/regeneration_log.jsonl",
        "tasks/8-1-latest-0-answerable-0/0/task.json",
        "tasks/8-1-latest-0-answerable-0/1/task.json",
        "tasks/8-2-latest-0-answerable-0/0/task.json",
        "tasks/8-2-latest-0-answerable-0/1/task.json",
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
        [SIMPLEST],
        1,
        BATCH_SEED,
        tmp_path,
        construction=refusing_first_draws,
    )

    saved = _filled(read_task(benchmark, tmp_path, SIMPLEST, 0))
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


@dataclass(frozen=True)
class _Inner:
    """A dataclass no saved shape uses, nested in another."""

    count: int
    note: str | None


@dataclass(frozen=True)
class _Unknown:
    """A dataclass the encoder was never told about."""

    colour: _Colour
    amount: ValueClass
    inner: _Inner
    by_place: Mapping[tuple[str, int, _Colour], int]
    inners: tuple[_Inner, ...]
    by_id: Mapping[NodeId, int] | None


def test_the_encoder_writes_a_dataclass_it_was_never_told_about() -> None:
    unknown = _Unknown(
        colour=_Colour.RED,
        amount=MonetaryAmount(Decimal("12.50")),
        inner=_Inner(3, None),
        by_place={("a", 1, _Colour.RED): 2, ("b", 0, _Colour.RED): 5},
        inners=(_Inner(1, "x"), _Inner(2, None)),
        by_id={NodeId("n1"): 4},
    )

    assert json_form(unknown) == {
        "colour": "red",
        "amount": {"class": "monetary_amount", "payload": "12.50"},
        "inner": {"count": 3, "note": None},
        "by_place": [[["a", 1, "red"], 2], [["b", 0, "red"], 5]],
        "inners": [{"count": 1, "note": "x"}, {"count": 2, "note": None}],
        "by_id": {"n1": 4},
    }


@dataclass(frozen=True)
class _Holding:
    """A dataclass holding something the forms can't write."""

    held: object


class _Opaque:
    """A class the forms have no written form for."""

    def __str__(self) -> str:
        """A string the encoder must never fall back on."""

        return "opaque"


@pytest.mark.parametrize(
    "held",
    [
        _Opaque(),
        1.5,
        frozenset({1}),
        frozenset({Contested(LastFour("1234"), LastFour("5678"))}),
        [1],
    ],
    ids=["class", "float", "set", "set of conflicts", "list"],
)
def test_an_object_the_forms_cant_write_is_refused_by_its_type(
    held: object,
) -> None:
    with pytest.raises(TypeError, match=rf"for {type(held).__name__}\b"):
        json_form(_Holding(held))


def test_a_writer_failing_after_the_report_leaves_no_task_file(
    task: Task, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_text = Path.write_text

    def failing_on_the_task(path: Path, data: str, **kwargs: Any) -> int:
        """Write a report as usual, and fail on the task."""

        if path.name.startswith("task.json"):
            raise OSError("disk full")
        return write_text(path, data, **kwargs)

    monkeypatch.setattr(Path, "write_text", failing_on_the_task)

    with pytest.raises(OSError, match="disk full"):
        write_task(tmp_path, BATCH_SEED, 1, task, ())

    assert sorted(
        str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*.json")
    ) == ["reports/8-1-latest-0-answerable-0/1.json"]


def test_a_batch_without_its_reports_still_reads_back_and_lists(
    benchmark: Benchmark, batch: Path, tmp_path: Path
) -> None:
    copy = tmp_path / "batch"
    shutil.copytree(batch, copy)
    shutil.rmtree(copy / "reports")

    listing = list_batch(benchmark, copy)

    assert [(task.cell, task.index, task.filled) for task in listing.tasks] == [
        (SIMPLEST, 0, True),
        (SIMPLEST, 1, True),
        (REFUSED, 0, False),
        (REFUSED, 1, False),
    ]
    for task in listing.tasks:
        saved = read_task(benchmark, copy, task.cell, task.index)
        assert saved == read_task(benchmark, batch, task.cell, task.index)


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
        construction=_refusing_one_cell,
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
        [SIMPLEST, REFUSED],
        2,
        BATCH_SEED,
        construction=_refusing_one_cell,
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


def _retry(reason: PlacementRefusal | DecoyFailure, level: Level) -> Retry:
    """A failed construction retry for the reason, at the level."""

    return Retry(
        Stage.CHALLENGE_CONSTRUCTION,
        level,
        reason,
        Outcome.FAILED,
        changes_content=True,
    )


# Two reasons of one value, from two enumerations.
_SHARING_A_VALUE = (
    _retry(PlacementRefusal.ANCHOR_TOO_CLOSE, Level.SESSION),
    _retry(DecoyFailure.ANCHOR_TOO_CLOSE, Level.BINDING),
)


def test_two_enumerations_sharing_a_value_read_back_apart(
    benchmark: Benchmark, tmp_path: Path
) -> None:
    write_batch(
        benchmark,
        [SIMPLEST],
        1,
        BATCH_SEED,
        tmp_path,
        construction=_retrying(*_SHARING_A_VALUE),
    )

    written = [
        json.loads(line)["reason"]
        for line in (tmp_path / "reports" / "regeneration_log.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    read = read_regeneration_log(tmp_path).records

    assert written == [
        {"enumeration": "PlacementRefusal", "value": "anchor_too_close"},
        {"enumeration": "DecoyFailure", "value": "anchor_too_close"},
    ]
    assert [type(record.reason) for record in read] == [
        PlacementRefusal,
        DecoyFailure,
    ]


@pytest.mark.parametrize(
    ("reason", "problem"),
    [
        (
            {"enumeration": "Colour", "value": "anchor_too_close"},
            "line 2.reason.enumeration names no reasons: 'Colour'",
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
        [SIMPLEST],
        1,
        BATCH_SEED,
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
    task: Task, tmp_path: Path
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
        write_task(tmp_path, BATCH_SEED, 1, task, [record])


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
            [SIMPLEST, TWO_VERSIONS],
            2,
            BATCH_SEED,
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
        saved = read_task(benchmark, stopped.out, SIMPLEST, index)
        assert isinstance(saved, SavedTask)

    listing = list_batch(benchmark, stopped.out)
    assert not listing.complete
    assert listing.tasks == (
        ListedTask(SIMPLEST, 0, filled=True),
        ListedTask(SIMPLEST, 1, filled=True),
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

    assert [(task.cell, task.index) for task in listing.tasks] == [
        (SIMPLEST, 0),
        (SIMPLEST, 1),
    ]
    with pytest.raises(SavedTaskError, match=r"0/task\.json: No such file"):
        read_task(benchmark, copy, TWO_VERSIONS, 0)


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
    """The stopped batch, its second task cut to its report, resumed."""

    out = tmp_path_factory.mktemp("resumed") / "batch"
    shutil.copytree(stopped.out, out)
    # A task stopped between its report and its task file.
    (out / "tasks" / "8-1-latest-0-answerable-0" / "1" / "task.json").unlink()
    # A temporary file no task of the resume writes again, so only the
    # resume's clearing removes it.
    finished = out / "tasks" / "8-1-latest-0-answerable-0" / "0"
    (finished / "task.json.tmp").write_text('{"metadata": ')
    # A file of the user's that shares the temporary suffix, which stays.
    (out / "notes.tmp").write_text("mine")
    built: list[int] = []

    complete_already = write_batch(
        benchmark,
        [SIMPLEST, TWO_VERSIONS],
        2,
        BATCH_SEED,
        out,
        construction=_recording(built),
        resume=True,
    )

    return Resumed(out, complete_already, tuple(built))


def test_a_resumed_batch_equals_one_built_in_one_go(
    benchmark: Benchmark, resumed: Resumed, tmp_path: Path
) -> None:
    whole = tmp_path / "whole"
    write_batch(benchmark, [SIMPLEST, TWO_VERSIONS], 2, BATCH_SEED, whole)

    assert not resumed.complete_already
    # Every file, so the leftover temporary file is gone too.
    assert files(resumed.out) == {**files(whole), "notes.tmp": b"mine"}
    assert len(files(whole)) == 10


def test_a_resume_builds_only_the_tasks_without_a_task_file(
    resumed: Resumed,
) -> None:
    # The first task is skipped; the second had its report only.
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
            cells,
            tasks_per_cell,
            seed,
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
            [SIMPLEST],
            1,
            BATCH_SEED,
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
            [SIMPLEST, TWO_VERSIONS],
            2,
            BATCH_SEED,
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
        [SIMPLEST, REFUSED],
        2,
        BATCH_SEED,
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
    write_batch(benchmark, SEVERAL_CELLS, 1, BATCH_SEED, out)

    return out


@pytest.fixture(scope="module")
def in_four_jobs(
    benchmark: Benchmark, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """The same batch, built in four jobs."""

    out = tmp_path_factory.mktemp("four_jobs") / "batch"
    write_batch(benchmark, SEVERAL_CELLS, 1, BATCH_SEED, out, jobs=4)

    return out


def test_a_batch_built_in_one_job_or_four_is_the_same_bytes(
    in_one_job: Path, in_four_jobs: Path
) -> None:
    assert files(in_four_jobs) == files(in_one_job)
    # Every task and its report, the regeneration log and the batch file.
    assert len(files(in_one_job)) == 10


def test_a_batch_built_in_several_jobs_reads_back_equal_to_one_in_memory(
    benchmark: Benchmark, in_four_jobs: Path
) -> None:
    built, regeneration_log = build_batch(
        benchmark, SEVERAL_CELLS, 1, BATCH_SEED
    )

    for task in map(_built, built):
        saved = _filled(
            read_task(benchmark, in_four_jobs, task.parameters.cell, 0)
        )
        assert saved.metadata.parameters == task.parameters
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
            [SIMPLEST, UNSPLIT, TWO_VERSIONS],
            2,
            BATCH_SEED,
            out,
            jobs=2,
        )

    return StoppedInJobs(out, raised.value)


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
        assert isinstance(read_task(benchmark, out, SIMPLEST, index), SavedTask)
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
