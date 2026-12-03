import datetime
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum, StrEnum, auto
from typing import cast

import pytest

from mbench.core.records.ids import NodeId
from mbench.core.values.calendar_date import CalendarDate
from mbench.core.values.contested import Contested
from mbench.core.values.day_offset import DayOffset
from mbench.core.values.protocol import ValueClass
from mbench.packs.finance import values as finance
from mbench.packs.finance.values import LastFour, MonetaryAmount
from mbench.packs.spec import LoadedPack
from mbench.startup import COMMITTED_CONFIG, Benchmark, load_benchmark
from mbench.written_form import FormError, Json, read_form, written_form
from tests.testpack import values as testpack
from tests.testpack.pack import LOADED_PACK as TEST_PACK
from tests.valuegate.pack import LOADED_PACK as VALUE_GATE_PACK
from tests.valuegate.pack import WickLength

# The value classes the tests read through, by tag.
VALUES: Mapping[str, type[ValueClass]] = {
    "monetary_amount": MonetaryAmount,
    "last_four": LastFour,
}


@dataclass(frozen=True)
class _Held:
    """A value, as a field declares one."""

    value: ValueClass


@dataclass(frozen=True)
class _Gold:
    """A set of values, as a key's gold declares one."""

    gold: frozenset[ValueClass]


@dataclass(frozen=True)
class _Dated:
    """A date, as a cue declares one."""

    date: datetime.date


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
    value: ValueClass, form: dict[str, Json]
) -> None:
    assert written_form(_Held(value)) == {"value": form}
    assert read_form({"value": form}, _Held, values=VALUES) == _Held(value)


class _StandIn:
    """A class a pack's table could give a tag instead of the written one."""

    def __init__(self, payload: str) -> None:
        """Keep the payload."""

        self.payload = payload

    def is_valid(self) -> bool:
        """Any payload, as the reader asks of every value."""

        return True


def test_a_value_is_read_through_the_tables_class_of_its_tag() -> None:
    form = written_form(_Held(MonetaryAmount(Decimal("26.40"))))
    # A table whose class of the tag is another than the one written.
    values = cast(Mapping[str, type[ValueClass]], {"monetary_amount": _StandIn})

    read = read_form(form, _Held, values=values)

    assert isinstance(read.value, _StandIn)


def test_a_value_of_an_unknown_class_tag_is_refused_by_the_tag() -> None:
    form: Json = {"value": {"class": "shoe_size", "payload": "9"}}

    with pytest.raises(FormError) as refused:
        read_form(form, _Held, values=VALUES)

    assert (refused.value.at, refused.value.problem) == (
        "value",
        "has no value class of tag 'shoe_size'",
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
def test_a_payload_its_class_finds_invalid_is_refused(payload: str) -> None:
    form: Json = {"value": {"class": "monetary_amount", "payload": payload}}

    with pytest.raises(FormError) as refused:
        read_form(form, _Held, values=VALUES)

    assert (refused.value.at, refused.value.problem) == (
        "value",
        f"is no valid monetary_amount: {payload!r}",
    )


# One valid value of every class each pack's relations use, and of the
# core's `DayOffset` and `CalendarDate`, the classes its loaded pack gives by
# tag. Every class goes through the value form here, whether or not a built
# task reaches it.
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
    CalendarDate(datetime.date(2022, 8, 4)),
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
    CalendarDate(datetime.date(2024, 2, 29)),
)
VALUE_GATE_VALUES = (
    WickLength("short"),
    DayOffset(Decimal("0")),
    CalendarDate(datetime.date(2026, 1, 1)),
)


@pytest.fixture(scope="module")
def benchmark() -> Benchmark:
    """The committed benchmark, on the finance pack."""

    return load_benchmark(COMMITTED_CONFIG)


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
    form = json.loads(json.dumps(written_form(_Held(value))))

    read = read_form(form, _Held, values=loaded.value_classes).value

    assert type(read) is type(value)
    assert read == value
    assert str(read.payload) == str(value.payload)  # type: ignore[attr-defined]


def test_a_calendar_date_is_written_as_its_tag_and_iso_date() -> None:
    held = _Held(CalendarDate(datetime.date(2022, 8, 4)))

    form = written_form(held)

    assert form == {
        "value": {"class": "calendar_date", "payload": "2022-08-04"}
    }


@pytest.mark.parametrize(
    "payload",
    [
        # No date at all.
        "4 August 2022",
        # An ISO spelling, but not the one written.
        "20220804",
        # No real day.
        "2022-02-30",
        # A day and a time.
        "2022-08-04T00:00:00",
    ],
)
def test_a_calendar_date_of_no_real_iso_date_is_refused(payload: str) -> None:
    form: Json = {"value": {"class": "calendar_date", "payload": payload}}

    with pytest.raises(FormError) as refused:
        read_form(form, _Held, values={CalendarDate.tag: CalendarDate})

    assert (refused.value.at, refused.value.problem) == (
        "value",
        f"is no valid calendar_date: {payload!r}",
    )


def test_a_date_is_written_iso() -> None:
    dated = _Dated(datetime.date(2022, 5, 1))

    form = written_form(dated)

    assert form == {"date": "2022-05-01"}
    assert type(read_form(form, _Dated).date) is datetime.date


def test_a_date_in_another_iso_spelling_is_refused() -> None:
    with pytest.raises(FormError) as refused:
        read_form({"date": "20220501"}, _Dated)

    assert (refused.value.at, refused.value.problem) == (
        "date",
        "needs an ISO date: '20220501'",
    )


def test_a_set_of_values_is_ordered_by_class_tag_then_payload() -> None:
    gold = _Gold(
        frozenset(
            {
                MonetaryAmount(Decimal("5.00")),
                LastFour("0471"),
                MonetaryAmount(Decimal("12.00")),
            }
        )
    )

    form = written_form(gold)
    read = read_form(form, _Gold, values=VALUES)

    # The payloads sort as strings, "12.00" before "5.00", not as numbers.
    assert form == {
        "gold": [
            {"class": "last_four", "payload": "0471"},
            {"class": "monetary_amount", "payload": "12.00"},
            {"class": "monetary_amount", "payload": "5.00"},
        ]
    }
    assert read == gold
    assert type(read.gold) is frozenset


def test_a_set_holding_one_value_twice_is_refused() -> None:
    amount: Json = {"class": "monetary_amount", "payload": "5.00"}

    with pytest.raises(FormError) as refused:
        read_form({"gold": [amount, amount]}, _Gold, values=VALUES)

    assert refused.value.at == "gold"
    assert refused.value.problem.startswith("holds a member twice")


def test_a_contested_is_written_as_its_tag_and_its_two_values() -> None:
    # Stored as 5.00 then 12.00, the order a set would not keep.
    contested = Contested(
        MonetaryAmount(Decimal("5.00")), MonetaryAmount(Decimal("12.00"))
    )

    form = written_form(contested)
    read = read_form(form, Contested, values=VALUES)

    assert form == {
        "class": "contested",
        "a": {"class": "monetary_amount", "payload": "5.00"},
        "b": {"class": "monetary_amount", "payload": "12.00"},
    }
    assert read == contested
    assert (read.a, read.b) == (contested.a, contested.b)


def test_a_contested_form_is_no_value() -> None:
    form = written_form(Contested(LastFour("0471"), LastFour("0417")))

    with pytest.raises(FormError) as refused:
        read_form({"value": form}, _Held, values=VALUES)

    assert refused.value.at == "value"
    assert refused.value.problem.startswith("is not a value: {'class': 'con")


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

    assert written_form(unknown) == {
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
        written_form(_Holding(held))


@dataclass(frozen=True)
class _Outer:
    """A dataclass holding others in a tuple."""

    label: str
    inners: tuple[_Inner, ...]


@pytest.mark.parametrize(
    ("cls", "form", "at"),
    [
        (_Inner, {"count": 1, "note": None, "colour": "blue"}, "colour"),
        (
            _Outer,
            {
                "label": "x",
                "inners": [{"count": 1, "note": None, "colour": "blue"}],
            },
            "inners[0].colour",
        ),
    ],
    ids=["top", "nested"],
)
def test_an_unknown_field_is_refused_by_its_path(
    cls: type, form: Json, at: str
) -> None:
    with pytest.raises(FormError) as refused:
        read_form(form, cls)

    assert (refused.value.at, refused.value.problem) == (at, "is not a field")


@dataclass(frozen=True)
class _Positive:
    """A dataclass whose constructor refuses what its field's type allows."""

    count: int

    def __post_init__(self) -> None:
        """Refuse a count below one."""

        if self.count < 1:
            raise ValueError(f"needs a count of 1 or more, not {self.count}")


def test_an_object_its_class_finds_invalid_is_refused() -> None:
    with pytest.raises(FormError) as refused:
        read_form({"count": 0}, _Positive)

    assert (refused.value.at, refused.value.problem) == (
        "",
        "is no _Positive: needs a count of 1 or more, not 0",
    )


@dataclass(frozen=True)
class _Place:
    """Where something sits: a dataclass written inline in another."""

    row: int
    column: int


@dataclass(frozen=True)
class _Marked:
    """A dataclass with an inline field between two others."""

    label: str
    place: _Place = field(metadata={"inline": True})
    count: int = 0


def test_an_inline_fields_fields_are_written_at_its_holders_level() -> None:
    marked = _Marked("x", _Place(2, 5), 3)

    form = written_form(marked)

    assert json.dumps(form) == (
        '{"label": "x", "row": 2, "column": 5, "count": 3}'
    )
    assert read_form(form, _Marked) == marked


def test_a_missing_inline_field_is_refused_at_its_holders_level() -> None:
    with pytest.raises(FormError) as refused:
        read_form({"label": "x", "row": 2, "count": 3}, _Marked)

    assert (refused.value.at, refused.value.problem) == ("column", "is missing")


class _Refusal(StrEnum):
    """Reasons one stage gives."""

    TOO_CLOSE = auto()


class _Failure(StrEnum):
    """Reasons another stage gives, one of the same value."""

    TOO_CLOSE = auto()


@dataclass(frozen=True)
class _Reasoned:
    """A dataclass holding a member of any enumeration."""

    reason: Enum = field(metadata={"named": True})


# The enumerations a reason is read through, by name.
REASONS: Mapping[str, type[Enum]] = {
    "_Refusal": _Refusal,
    "_Failure": _Failure,
}


def test_two_enumerations_sharing_a_value_read_back_apart() -> None:
    forms = [
        written_form(_Reasoned(_Refusal.TOO_CLOSE)),
        written_form(_Reasoned(_Failure.TOO_CLOSE)),
    ]

    read = [
        read_form(form, _Reasoned, enumerations=REASONS).reason
        for form in forms
    ]

    assert forms == [
        {"reason": {"enumeration": "_Refusal", "value": "too_close"}},
        {"reason": {"enumeration": "_Failure", "value": "too_close"}},
    ]
    assert [type(reason) for reason in read] == [_Refusal, _Failure]


def test_a_member_of_an_enumeration_not_in_the_table_is_refused() -> None:
    form = written_form(_Reasoned(_Colour.RED))

    with pytest.raises(FormError) as refused:
        read_form(form, _Reasoned, enumerations=REASONS)

    assert (refused.value.at, refused.value.problem) == (
        "reason.enumeration",
        "names no known enumeration: '_Colour'",
    )
