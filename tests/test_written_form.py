import datetime
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum, StrEnum, auto
from fractions import Fraction
from typing import cast

import pytest

from mbench.core.records.ids import NodeId
from mbench.core.values.calendar_date import CalendarDate
from mbench.core.values.contested import Contested
from mbench.core.values.protocol import ValueClass
from mbench.packs.finance.values import LastFour, MonetaryAmount
from mbench.written_form import FormError, Json, read_form, written_form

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


def test_a_calendar_date_is_written_as_its_tag_and_iso_date() -> None:
    held = _Held(CalendarDate(datetime.date(2022, 8, 4)))

    form = written_form(held)

    assert form == {
        "value": {"class": "calendar_date", "payload": "2022-08-04"}
    }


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


class _Shade(StrEnum):
    """An enumeration whose members sort by value, not declared order."""

    RED = auto()
    BLUE = auto()


@dataclass(frozen=True)
class _Tagged:
    """Sets of plain members, as a score declares them."""

    shades: frozenset[_Shade]
    ids: frozenset[NodeId]
    indices: frozenset[int]


def test_a_set_of_plain_members_is_written_in_their_order() -> None:
    tagged = _Tagged(
        shades=frozenset(_Shade),
        ids=frozenset({NodeId("n2"), NodeId("n10")}),
        indices=frozenset({10, 2}),
    )

    form = written_form(tagged)

    # Strings as strings, so "n10" before "n2"; numbers as numbers.
    assert form == {
        "shades": ["blue", "red"],
        "ids": ["n10", "n2"],
        "indices": [2, 10],
    }
    assert read_form(form, _Tagged) == tagged


@dataclass(frozen=True)
class _Ratio:
    """A fraction, as a score's precision declares one."""

    share: Fraction | None


@pytest.mark.parametrize(
    "share", [Fraction(1, 3), Fraction(0), Fraction(1), None], ids=str
)
def test_a_fraction_reads_back_equal(
    share: Fraction | None,
) -> None:
    form = written_form(_Ratio(share))

    assert read_form(form, _Ratio) == _Ratio(share)


def test_a_third_is_written_as_one_over_three_exactly() -> None:
    form = written_form(_Ratio(Fraction(2, 6)))

    assert form == {"share": {"numerator": 1, "denominator": 3}}
    assert json.loads(json.dumps(form)) == form


@pytest.mark.parametrize(
    ("share", "problem"),
    [
        ({"numerator": 2, "denominator": 6}, "is not in lowest terms"),
        ({"numerator": 1, "denominator": 0}, "needs a positive denominator"),
        ({"numerator": 1, "denominator": -3}, "needs a positive denominator"),
    ],
    ids=["not lowest", "zero", "negative"],
)
def test_a_fraction_written_otherwise_is_refused(
    share: Json, problem: str
) -> None:
    with pytest.raises(FormError) as refused:
        read_form({"share": share}, _Ratio)

    assert refused.value.at == "share"
    assert refused.value.problem.startswith(problem)


@dataclass(frozen=True)
class _Priced:
    """A float, as a call's reported cost declares one."""

    cost: float | None


@pytest.mark.parametrize("cost", [0.0012345678901234, 0.0, 3.0, None])
def test_a_float_reads_back_equal(cost: float | None) -> None:
    form = written_form(_Priced(cost))

    read = read_form(json.loads(json.dumps(form)), _Priced)

    assert read == _Priced(cost)
    assert type(read.cost) is type(cost)


def test_a_whole_number_reads_as_a_float() -> None:
    read = read_form({"cost": 2}, _Priced)

    assert read == _Priced(2.0)
    assert type(read.cost) is float


@pytest.mark.parametrize(
    "cost", [math.inf, -math.inf, math.nan], ids=["inf", "-inf", "nan"]
)
def test_a_float_that_is_no_number_is_never_written(cost: float) -> None:
    with pytest.raises(TypeError, match="no written form for float"):
        written_form(_Priced(cost))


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
        1j,
        frozenset({1, "a"}),
        frozenset({Contested(LastFour("1234"), LastFour("5678"))}),
        [1],
    ],
    ids=["class", "complex", "mixed set", "set of conflicts", "list"],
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

    reason: Enum


@dataclass(frozen=True)
class _Coloured:
    """A dataclass holding a member of one enumeration."""

    colour: _Colour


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


def test_a_bare_enum_field_is_written_named_and_a_concrete_one_is_not() -> None:
    # A bare Enum field can't be read back without its enumeration's name; a
    # concrete one's type already says it.
    assert written_form(_Reasoned(_Colour.RED)) == {
        "reason": {"enumeration": "_Colour", "value": "red"}
    }
    assert written_form(_Coloured(_Colour.RED)) == {"colour": "red"}


def test_a_member_of_an_enumeration_not_in_the_table_is_refused() -> None:
    form = written_form(_Reasoned(_Colour.RED))

    with pytest.raises(FormError) as refused:
        read_form(form, _Reasoned, enumerations=REASONS)

    assert (refused.value.at, refused.value.problem) == (
        "reason.enumeration",
        "names no known enumeration: '_Colour'",
    )
