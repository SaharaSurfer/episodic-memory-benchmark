from collections.abc import Mapping, Set
from dataclasses import fields
from functools import cache
from types import MappingProxyType
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from _typeshed import DataclassInstance


def freeze[K, V](mapping: Mapping[K, V]) -> Mapping[K, V]:
    """A read-only copy, so later changes to the given map don't reach it."""

    return MappingProxyType(dict(mapping))


def freeze_nested[K, V](mapping: Mapping[K, V]) -> Mapping[K, V]:
    """A read-only copy whose nested maps are read-only and sets frozen."""

    # Kept apart so `freeze` stays shallow: the folds call it on every step
    # to grow their tables, whose values hold no map or set to walk.
    return MappingProxyType(
        {key: _freeze_value(value) for key, value in mapping.items()}
    )


def _freeze_value[T](value: T) -> T:
    """The value with every map in it read-only and every set frozen."""

    if isinstance(value, Mapping):
        return cast(T, freeze_nested(value))
    if isinstance(value, Set):
        return cast(T, frozenset(value))

    return value


def freeze_fields(record: "DataclassInstance") -> None:
    """Hold every mapping field read-only, nested maps and sets too."""

    for name in _init_fields(type(record)):
        value = getattr(record, name)
        if isinstance(value, Mapping):
            object.__setattr__(record, name, freeze_nested(value))


# Kept per class: every record built asks for the same fields.
@cache
def _init_fields(cls: "type[DataclassInstance]") -> tuple[str, ...]:
    """The names of the fields the class's init sets."""

    # A field set after init is the record's own to fill, not the caller's,
    # and may not be set yet.
    return tuple(
        record_field.name for record_field in fields(cls) if record_field.init
    )
