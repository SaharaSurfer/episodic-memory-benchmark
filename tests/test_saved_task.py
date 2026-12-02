import datetime
import json
from collections.abc import Callable, Sequence
from dataclasses import fields, replace
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from mbench.challenge.construction import (
    Challenge,
    NoCandidateLeft,
    Provenance,
    construct_challenge,
)
from mbench.challenge.cue import CueForm
from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.config import BenchmarkConfig, Cell
from mbench.core.records.log import Log
from mbench.core.regeneration_log import RegenerationLog
from mbench.core.values.contested import Contested
from mbench.core.values.day_offset import DayOffset
from mbench.core.values.protocol import ValueClass
from mbench.packs.finance import values as finance
from mbench.packs.finance.values import LastFour, MonetaryAmount
from mbench.packs.spec import Direction, LoadedPack
from mbench.saved_task import (
    SavedTask,
    SavedTaskError,
    UnfilledSavedTask,
    contested_form,
    contested_of,
    read_task,
    value_form,
    value_of,
    write_task,
)
from mbench.startup import COMMITTED_CONFIG, Benchmark, load_benchmark
from mbench.task import task_on, task_parameters
from mbench.task_builder import Task, UnfilledTask, build_task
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
    write_task(tmp_path, BATCH_SEED, 1, task)

    assert (
        tmp_path / "tasks" / "8-1-latest-0-answerable-0" / "1" / "task.json"
    ).is_file()


def test_a_saved_task_holds_its_metadata_target_spec_and_key(
    task: Task, tmp_path: Path
) -> None:
    path = write_task(tmp_path, BATCH_SEED, 1, task)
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
    write_task(tmp_path, BATCH_SEED, 1, task)

    saved = _filled(read_task(benchmark, tmp_path, SIMPLEST, 1))

    assert saved.metadata.parameters == task.parameters
    assert saved.target_spec == task.challenge.target_spec
    assert saved.evaluation_key == task.challenge.evaluation_key
    assert saved.evaluation_key.gold == MonetaryAmount(Decimal("0.00"))


def test_a_mapping_keyed_by_other_than_id_is_written_as_pairs(
    task: Task, tmp_path: Path
) -> None:
    path = write_task(tmp_path, BATCH_SEED, 1, task)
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
    write_task(tmp_path, BATCH_SEED, 0, redrawn)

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
    write_task(tmp_path, BATCH_SEED, 1, task)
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
    first = write_task(tmp_path / "first", BATCH_SEED, 1, task).read_bytes()
    second = write_task(tmp_path / "second", BATCH_SEED, 1, task).read_bytes()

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
        write_task(tmp_path, BATCH_SEED, 1, task)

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

    return write_task(batch, BATCH_SEED, index, dated[form])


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
    path = write_task(tmp_path, BATCH_SEED, CONFLICTING[1], conflicting)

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
    path = write_task(tmp_path, BATCH_SEED, CONFLICTING[1], mixed)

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
    path = write_task(tmp_path, BATCH_SEED, CONFLICTING[1], conflicting)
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
    path = write_task(tmp_path, BATCH_SEED, ABSENT[1], absent)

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
    absent_path = write_task(tmp_path, BATCH_SEED, ABSENT[1], absent)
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
    path = write_task(tmp_path, BATCH_SEED, 1, task)
    path.write_text(path.read_text()[:-20])

    _refused(benchmark, tmp_path, f"{path}: not JSON")


def test_a_file_that_is_not_text_is_refused_by_name(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    path = write_task(tmp_path, BATCH_SEED, 1, task)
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
    path = write_task(tmp_path, BATCH_SEED, 1, task)
    _rewritten(path, lambda document: sits(document).pop(held))

    _refused(benchmark, tmp_path, f"{path}: {at}{held} is missing")


@pytest.mark.parametrize("at", OBJECTS)
def test_an_unknown_field_is_refused_by_file_and_field(
    benchmark: Benchmark, task: Task, tmp_path: Path, at: str
) -> None:
    sits, _ = OBJECTS[at]
    path = write_task(tmp_path, BATCH_SEED, 1, task)
    _rewritten(path, lambda document: sits(document).update(colour="blue"))

    _refused(benchmark, tmp_path, f"{path}: {at}colour is not a field")


@pytest.mark.parametrize("dropped", ["target_spec", "evaluation_key"])
def test_a_task_holding_only_one_of_spec_and_key_is_refused(
    benchmark: Benchmark, task: Task, tmp_path: Path, dropped: str
) -> None:
    # Only both absent marks an unfilled task.
    path = write_task(tmp_path, BATCH_SEED, 1, task)
    _rewritten(path, lambda document: document.pop(dropped))

    _refused(benchmark, tmp_path, f"{path}: {dropped} is missing")


def test_a_file_whose_top_level_is_no_object_is_refused_by_name(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    path = write_task(tmp_path, BATCH_SEED, 1, task)
    path.write_text("[]")

    _refused(benchmark, tmp_path, f"{path}: needs an object, not []")


def test_a_value_of_an_unknown_class_tag_is_refused_by_the_tag(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    path = write_task(tmp_path, BATCH_SEED, 1, task)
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
    path = write_task(tmp_path, BATCH_SEED, 1, task)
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
    path = write_task(tmp_path, BATCH_SEED, 1, unfilled)

    assert list(json.loads(path.read_text())) == ["metadata"]


def test_an_unfilled_task_ended_on_no_seed_and_drew_the_cap(
    unfilled: UnfilledTask, tmp_path: Path
) -> None:
    path = write_task(tmp_path, BATCH_SEED, 1, unfilled)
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
    write_task(tmp_path, BATCH_SEED, 1, unfilled)

    saved = read_task(benchmark, tmp_path, SIMPLEST, 1)

    assert isinstance(saved, UnfilledSavedTask)
    assert saved.metadata.parameters == unfilled.parameters
    assert saved.metadata.ended_on_scenario_seed is None
    assert [field.name for field in fields(saved)] == ["metadata"]


def test_a_filled_task_ended_on_no_seed_is_refused(
    benchmark: Benchmark, task: Task, tmp_path: Path
) -> None:
    path = write_task(tmp_path, BATCH_SEED, 1, task)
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
    path = write_task(tmp_path, BATCH_SEED, 1, unfilled)
    _rewritten(
        path,
        lambda document: document["metadata"].update(ended_on_scenario_seed=3),
    )

    _refused(
        benchmark,
        tmp_path,
        f"{path}: metadata.ended_on_scenario_seed needs null",
    )
