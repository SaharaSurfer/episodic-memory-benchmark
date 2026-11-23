import random
from decimal import Decimal
from typing import Any

import pytest

from mbench.core.values.day_offset import DayOffset
from mbench.core.values.protocol import UniquenessScope
from mbench.core.values.samplers import Range, draw
from tests.value_class_contract import (
    DECIMAL_CHECKS,
    VALUE_CHECKS,
    ClassCase,
    ContractCheck,
    checks_for,
)

# A float sneaks past the type checker only through Any.
FLOAT: Any = 3.0


def _offset(text: str) -> DayOffset:
    return DayOffset(Decimal(text))


CASE: ClassCase[Any] = ClassCase(
    DayOffset,
    valid=[_offset("0"), _offset("1"), _offset("-7"), _offset("365")],
    invalid=[
        _offset("0.5"),
        _offset("-1.25"),
        _offset("Infinity"),
        _offset("-Infinity"),
        _offset("NaN"),
        DayOffset(FLOAT),
    ],
    equal_pairs=[
        (_offset("3"), _offset("3.0")),
        (_offset("-0"), _offset("0")),
        (_offset("1E+1"), _offset("10")),
    ],
)


@pytest.mark.parametrize(
    "check", checks_for(CASE), ids=lambda check: check.__name__
)
def test_a_day_offset_honours_the_contract(check: ContractCheck) -> None:
    check(CASE)


def test_a_day_offset_gets_the_value_and_decimal_checks_only() -> None:
    assert checks_for(CASE) == VALUE_CHECKS + DECIMAL_CHECKS


def test_a_day_offset_has_its_tag_and_no_uniqueness_scope() -> None:
    assert DayOffset.tag == "day_offset"
    assert DayOffset.scope is UniquenessScope.NONE


def test_a_range_of_offsets_draws_only_valid_offsets_and_reaches_each() -> None:
    sampler = Range(DayOffset, Decimal("-7"), Decimal("-1"), Decimal("1"))
    stream = random.Random(0)

    drawn = {draw(sampler, stream) for _ in range(200)}

    assert drawn == {DayOffset(Decimal(-n)) for n in range(1, 8)}
    assert all(offset is not None and offset.is_valid() for offset in drawn)
