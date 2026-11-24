from collections.abc import Mapping, Set
from dataclasses import dataclass, field

import pytest

from mbench.core.records.frozen import freeze_fields


@dataclass(frozen=True)
class _Record:
    """A record holding one of each kind of field the helper meets."""

    table: Mapping[str, int] = field(default_factory=dict)
    nested: Mapping[str, Mapping[str, int]] = field(default_factory=dict)
    sets: Mapping[str, Set[str]] = field(default_factory=dict)
    items: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Hold the mapping fields read-only."""

        freeze_fields(self)


@dataclass(frozen=True)
class _Deriving:
    """A record with a table it derives itself, after the helper runs."""

    table: Mapping[str, int] = field(default_factory=dict)
    derived: Mapping[str, int] = field(init=False)

    def __post_init__(self) -> None:
        """Hold the mapping fields read-only, leaving the derived one unset."""

        freeze_fields(self)


def test_a_mapping_field_is_read_only() -> None:
    record = _Record(table={"a": 1})

    with pytest.raises(TypeError, match="item assignment"):
        record.table["a"] = 2  # type: ignore[index]


def test_a_nested_mapping_is_read_only() -> None:
    record = _Record(nested={"outer": {"inner": 1}})

    with pytest.raises(TypeError, match="item assignment"):
        record.nested["outer"]["inner"] = 2  # type: ignore[index]


def test_a_nested_set_becomes_a_frozen_set() -> None:
    record = _Record(sets={"a": {"x"}})

    assert type(record.sets["a"]) is frozenset


def test_a_field_not_yet_set_when_the_helper_runs_is_skipped() -> None:
    record = _Deriving(table={"a": 1})

    assert not hasattr(record, "derived")


def test_a_field_that_is_no_mapping_is_left_alone() -> None:
    items = [1, 2]

    record = _Record(items=items)

    assert record.items is items


def test_a_later_change_to_the_callers_nested_dict_does_not_leak() -> None:
    inner = {"inner": 1}
    record = _Record(nested={"outer": inner})

    inner["inner"] = 2

    assert record.nested == {"outer": {"inner": 1}}
