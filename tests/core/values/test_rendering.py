from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import ClassVar

import pytest

from mbench.core.values.calendar_date import CalendarDate
from mbench.core.values.day_offset import DayOffset
from mbench.core.values.protocol import ValueClass
from mbench.core.values.rendering import (
    can_say,
    compared_class,
    read_said_date,
    read_session_label,
    read_stored,
    said_date,
    say,
    session_label,
    stored_as_number,
    stored_string,
    twin_form,
)
from mbench.packs.finance import values as finance
from mbench.packs.spec import LoadedPack
from mbench.startup import COMMITTED_CONFIG, Benchmark, load_benchmark
from tests.testpack import values as testpack
from tests.testpack.pack import LOADED_PACK as TEST_PACK
from tests.testpack.values import CaseKind, LastFour, MonetaryAmount
from tests.valuegate.pack import LOADED_PACK as VALUE_GATE_PACK
from tests.valuegate.pack import WickLength


def _offset(days: int) -> DayOffset:
    return DayOffset(Decimal(days))


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        (date(2026, 3, 3), "3 March 2026"),
        (date(2025, 12, 30), "30 December 2025"),
    ],
)
def test_a_calendar_date_is_said_in_the_said_date_form(
    day: date, expected: str
) -> None:
    assert say(CalendarDate(day)) == expected


def test_a_pack_value_is_said_through_its_render_hint() -> None:
    amount = MonetaryAmount(Decimal("1234.56"))

    assert say(amount) == amount.render()


def test_a_day_offset_is_never_said_as_it_is() -> None:
    with pytest.raises(TypeError, match="day offset"):
        say(_offset(3))


@dataclass(frozen=True)
class Unrendered(ValueClass):
    """A digit with no render hint, which nothing can say."""

    tag: ClassVar[str] = "unrendered"
    payload: int

    def is_valid(self) -> bool:
        """A digit is 0 to 9."""

        return 0 <= self.payload <= 9


def test_a_value_whose_class_has_no_render_hint_is_refused() -> None:
    with pytest.raises(TypeError, match="no render hint"):
        say(Unrendered(3))


class RenderIsNotAMethod(Unrendered):
    """A class whose `render` is a string, not a render hint."""

    render: ClassVar[str] = "three"


class NamedDayOffset(DayOffset):
    """A day offset under another name, still compared as its day."""


@pytest.mark.parametrize(
    ("cls", "expected"),
    [
        pytest.param(CalendarDate, True, id="a-calendar-date"),
        pytest.param(MonetaryAmount, True, id="a-render-hint"),
        pytest.param(DayOffset, False, id="a-day-offset"),
        pytest.param(Unrendered, False, id="no-render-hint"),
        pytest.param(
            RenderIsNotAMethod, False, id="a-render-that-is-no-method"
        ),
    ],
)
def test_the_core_can_say_a_calendar_date_or_a_class_with_a_render_hint(
    cls: type[ValueClass], expected: bool
) -> None:
    assert can_say(cls) is expected


@pytest.mark.parametrize(
    ("cls", "expected"),
    [
        pytest.param(DayOffset, CalendarDate, id="a-day-offset"),
        pytest.param(NamedDayOffset, CalendarDate, id="a-day-offset-subclass"),
        pytest.param(MonetaryAmount, MonetaryAmount, id="any-other-class"),
    ],
)
def test_a_day_offset_relation_is_compared_as_calendar_dates(
    cls: type[ValueClass], expected: type[ValueClass]
) -> None:
    assert compared_class(cls) is expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param(
            MonetaryAmount(Decimal("26.40")), "26.40", id="a-stored-value"
        ),
        pytest.param(
            CalendarDate(date(2022, 8, 4)), "4 August 2022", id="a-said-date"
        ),
    ],
)
def test_a_twin_writes_a_value_stored_and_a_date_said(
    value: ValueClass, expected: str
) -> None:
    assert twin_form(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param(
            MonetaryAmount(Decimal("26.40")), "26.40", id="trailing-zeros"
        ),
        pytest.param(LastFour("0471"), "0471", id="leading-zeros"),
        pytest.param(
            CaseKind("fraud_report"), "fraud_report", id="a-stored-member"
        ),
        pytest.param(_offset(-3), "-3", id="a-day-offset-is-its-offset"),
        pytest.param(
            CalendarDate(date(2022, 8, 4)),
            "2022-08-04",
            id="a-calendar-date-is-its-iso-date",
        ),
    ],
)
def test_a_value_is_stored_as_its_payload_string(
    value: ValueClass, expected: str
) -> None:
    assert stored_string(value) == expected


def test_a_value_whose_payload_has_no_stored_string_is_refused() -> None:
    with pytest.raises(TypeError, match="no stored string"):
        stored_string(Unrendered(3))


# One valid value of every class each pack's relations use, and of the
# core's `DayOffset` and `CalendarDate`, the classes its loaded pack gives by
# tag. Every class's stored form is read back below, whether or not a built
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
    CalendarDate(date(2022, 8, 4)),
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
    CalendarDate(date(2024, 2, 29)),
)
VALUE_GATE_VALUES = (
    WickLength("short"),
    DayOffset(Decimal("0")),
    CalendarDate(date(2026, 1, 1)),
)

# Per pack whose classes are covered, how its loaded pack is found and its
# values; the finance pack is the benchmark's.
PACKS: dict[
    str, tuple[Callable[[Benchmark], LoadedPack], tuple[ValueClass, ...]]
] = {
    "finance": (lambda benchmark: benchmark.pack, FINANCE_VALUES),
    "test": (lambda _: TEST_PACK, TEST_PACK_VALUES),
    "value gate": (lambda _: VALUE_GATE_PACK, VALUE_GATE_VALUES),
}


@pytest.fixture(scope="module")
def benchmark() -> Benchmark:
    """The committed benchmark, on the finance pack."""

    return load_benchmark(COMMITTED_CONFIG)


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
    "value",
    [
        pytest.param(value, id=f"{pack}-{type(value).__qualname__}")
        for pack, (_, values) in PACKS.items()
        for value in values
    ],
)
def test_every_value_class_reads_its_stored_form_back_equal(
    value: ValueClass,
) -> None:
    read = read_stored(type(value), stored_string(value))

    assert read is not None
    assert type(read) is type(value)
    assert read == value
    assert stored_string(read) == stored_string(value)


@pytest.mark.parametrize(
    ("cls", "text"),
    [
        # Not a decimal at all.
        pytest.param(MonetaryAmount, "twelve", id="no-decimal"),
        # A decimal, spelled other than the core writes it.
        pytest.param(MonetaryAmount, " 1.00", id="a-decimal-padded"),
        pytest.param(MonetaryAmount, "100E-2", id="a-decimal-in-exponent"),
        # No date at all.
        pytest.param(CalendarDate, "4 August 2022", id="a-said-date"),
        # An ISO spelling, but not the one written.
        pytest.param(CalendarDate, "20220804", id="a-basic-iso-date"),
        # No real day.
        pytest.param(CalendarDate, "2022-02-30", id="no-real-day"),
        # A day and a time.
        pytest.param(CalendarDate, "2022-08-04T00:00:00", id="a-datetime"),
    ],
)
def test_text_other_than_a_stored_form_as_written_is_not_read(
    cls: type[ValueClass], text: str
) -> None:
    assert read_stored(cls, text) is None


def test_a_class_whose_payload_has_no_stored_form_is_refused() -> None:
    with pytest.raises(TypeError, match="no stored form"):
        read_stored(Unrendered, "3")


@pytest.mark.parametrize(
    ("cls", "expected"),
    [
        pytest.param(MonetaryAmount, True, id="a-decimal"),
        pytest.param(DayOffset, True, id="a-day-offset"),
        pytest.param(LastFour, False, id="a-string"),
        pytest.param(CalendarDate, False, id="a-date"),
    ],
)
def test_a_class_of_decimal_payload_is_stored_as_a_number(
    cls: type[ValueClass], expected: bool
) -> None:
    assert stored_as_number(cls) is expected


@pytest.mark.parametrize(
    ("index", "expected"), [(3, "S-03"), (10, "S-10"), (100, "S-100")]
)
def test_a_session_label_pads_its_index_to_two_digits(
    index: int, expected: str
) -> None:
    assert session_label(index) == expected


@pytest.mark.parametrize(("label", "index"), [("S-03", 3), ("S-112", 112)])
def test_a_session_label_is_read_back_as_its_index(
    label: str, index: int
) -> None:
    assert read_session_label(label) == index


@pytest.mark.parametrize(
    "label",
    [
        "S-3",
        "s-03",
        "3",
        "S-03 ",
        " S-03",
        "S-003",
        "S03",
        "S-٠٣",
        # An index too long for the core to write a label for.
        "S-1" + "0" * 5000,
    ],
)
def test_a_session_label_written_another_way_is_not_read(label: str) -> None:
    assert read_session_label(label) is None


@pytest.mark.parametrize(
    "day", [date(2022, 3, 3), date(2024, 2, 29), date(2026, 12, 31)]
)
def test_a_said_date_is_read_back_as_its_day(day: date) -> None:
    assert read_said_date(said_date(day)) == day


@pytest.mark.parametrize(
    "text",
    [
        "2022-03-03",
        "March 3, 2022",
        "03 March 2022",
        "3 march 2022",
        "3 Mar 2022",
        "3 March 22",
        "3 March 02022",
        "3  March 2022",
        " 3 March 2022",
        "31 February 2022",
        "29 February 2023",
        "0 March 2022",
    ],
)
def test_a_date_not_exactly_the_said_form_of_a_real_day_is_not_read(
    text: str,
) -> None:
    assert read_said_date(text) is None
