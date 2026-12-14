import datetime
import math
import types
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from enum import Enum
from fractions import Fraction
from functools import cache
from typing import (
    Any,
    NamedTuple,
    NewType,
    TypeAliasType,
    Union,
    cast,
    get_args,
    get_origin,
    get_type_hints,
)

from mbench.core.records.ids import NodeId
from mbench.core.values.contested import Contested
from mbench.core.values.protocol import ValueClass
from mbench.core.values.rendering import read_stored, stored_string

# A JSON document as the standard library reads and writes it.
type Json = None | bool | int | float | str | list[Json] | dict[str, Json]

# A form that holds no value, or no member of a bare enumeration, is read
# through no table.
_NO_TABLE: Mapping[str, Any] = types.MappingProxyType({})


class FormError(ValueError):
    """A form that can't be read as its type: the field, and the problem."""

    def __init__(self, at: str, problem: str) -> None:
        """Hold the field's path, empty for the whole form, and the problem."""

        super().__init__(at, problem)
        self.at = at
        self.problem = problem

    def __str__(self) -> str:
        """The field's path, then the problem."""

        return f"{self.at} {self.problem}" if self.at else self.problem


def written_form(value: object) -> Json:
    """The value as written, any dataclass field by field in declared order."""

    return _form(value, object)


def read_form[T](
    form: Json,
    cls: type[T],
    *,
    values: Mapping[str, type[ValueClass]] = _NO_TABLE,
    enumerations: Mapping[str, type[Enum]] = _NO_TABLE,
) -> T:
    """The form read as the type; values by class tag, enumerations by name."""

    return cast(T, _Reader(values, enumerations).read(form, cls, ""))


class _Field(NamedTuple):
    """A field a dataclass's init takes, as the forms see it."""

    name: str
    hint: Any
    # Whether its fields are written at the level of the object holding it.
    inline: bool
    # Whether its member is written with its enumeration's name: declared
    # as any enumeration's, its value alone can't be read back, since two
    # enumerations may share one.
    named: bool


def _form(value: object, hint: Any) -> Json:
    """The value as written, read as the type its field declares."""

    # The hint is the type the value's field declares, which tells a mapping
    # keyed by id from one keyed by anything else. A field declared through
    # an alias or as one of several types is read as the arm the value is.
    hint = _arm_of(hint, value)

    # Before str and int: an enumeration's members are both.
    if isinstance(value, Enum):
        return _form(value.value, object)
    if value is None or isinstance(value, bool | int | str):
        return value
    # JSON has no number that isn't finite.
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TypeError(f"no written form for float {value!r}")
        return value
    # Exactly, which a float would not be; always in lowest terms.
    if isinstance(value, Fraction):
        return {"numerator": value.numerator, "denominator": value.denominator}
    if isinstance(value, datetime.date):
        return value.isoformat()
    # Before the value classes: a conflict has a tag too.
    if isinstance(value, Contested):
        return {
            "class": Contested.tag,
            "a": _value_form(value.a),
            "b": _value_form(value.b),
        }
    # A class with a tag is a value class.
    if hasattr(type(value), "tag"):
        return _value_form(cast(ValueClass, value))
    # A set is written in an order of its own so the file is stable.
    if isinstance(value, frozenset):
        return _set_form(value)
    if isinstance(value, tuple):
        return [
            _form(item, item_hint)
            for item, item_hint in zip(
                value, _item_hints(hint, len(value)), strict=True
            )
        ]
    if isinstance(value, Mapping):
        key_hint, item_hint = get_args(hint) or (object, object)
        if key_hint is NodeId:
            return {key: _form(item, item_hint) for key, item in value.items()}
        return [
            [_form(key, key_hint), _form(item, item_hint)]
            for key, item in value.items()
        ]
    if is_dataclass(value) and not isinstance(value, type):
        return _dataclass_form(value)

    raise TypeError(f"no written form for {type(value).__name__}")


def _dataclass_form(value: object) -> dict[str, Json]:
    """The dataclass's fields in declared order, inline ones' in place."""

    cls: type = type(value)
    # Its names are checked first, so an inline field never hides another.
    _written_names(cls)

    form: dict[str, Json] = {}
    for field in _fields_of(cls):
        held = getattr(value, field.name)
        written = _named_form(held) if field.named else _form(held, field.hint)
        if field.inline:
            form.update(cast(dict[str, Json], written))
        else:
            form[field.name] = written

    return form


def _named_form(member: object) -> dict[str, Json]:
    """The member as written with its enumeration's name, then its value."""

    if not isinstance(member, Enum):
        raise TypeError(f"no named form for {type(member).__name__}")

    return {
        "enumeration": type(member).__name__,
        "value": _form(member.value, object),
    }


def _set_form(value: frozenset[object]) -> list[Json]:
    """The set's members, values by class tag then payload, else in order."""

    if all(
        hasattr(type(item), "tag") and not isinstance(item, Contested)
        for item in value
    ):
        forms = [_value_form(cast(ValueClass, item)) for item in value]
        return [form for form in sorted(forms, key=_by_tag_then_payload)]

    # Plain members, enumerations' by value, of one type that sorts: strings
    # as strings and integers as numbers.
    plain = [_form(item, object) for item in value]
    for kind in (str, int):
        if all(type(form) is kind for form in plain):
            return sorted(cast(list[Any], plain))

    raise TypeError("no written form for frozenset of mixed members")


def _value_form(value: ValueClass) -> dict[str, Json]:
    """The value as written: its class tag and its payload as a string."""

    return {"class": value.tag, "payload": stored_string(value)}


def _arm_of(hint: Any, value: object) -> Any:
    """The hint without its alias, and of a union the arm the value is of."""

    if isinstance(hint, TypeAliasType):
        hint = hint.__value__
    # Only a container's hint tells anything, so only a generic arm is
    # looked for; a protocol arm such as a value's can't be asked anyway.
    if isinstance(hint, types.UnionType) or get_origin(hint) is Union:
        for arm in get_args(hint):
            arm = _arm_of(arm, value)
            origin = get_origin(arm)
            if isinstance(origin, type) and isinstance(value, origin):
                return arm

        return object

    return hint


def _item_hints(hint: Any, length: int) -> tuple[Any, ...]:
    """The types a tuple's hint declares for each of its items."""

    args = get_args(hint)
    if len(args) == 2 and args[1] is Ellipsis:
        return (args[0],) * length
    # A fixed tuple, such as a mapping's key, declares one per position.
    if len(args) == length:
        return args

    return (object,) * length


class _Reader:
    """Reads a form back as the types its fields declare."""

    def __init__(
        self,
        values: Mapping[str, type[ValueClass]],
        enumerations: Mapping[str, type[Enum]],
    ) -> None:
        """Read values through their classes by tag, enumerations by name."""

        self._values = values
        self._enumerations = enumerations

    def read(self, form: Json, hint: Any, at: str) -> object:
        """The form read as the hint, of any shape a field declares."""

        origin = get_origin(hint)
        if isinstance(hint, types.UnionType) or origin is Union:
            return self._union(form, get_args(hint), at)
        if isinstance(hint, NewType):
            return self.read(form, hint.__supertype__, at)
        if hint is ValueClass:
            return self._value(form, at)
        # Before the dataclasses: a conflict is one, written with its tag.
        if hint is Contested:
            return self._contested(form, at)
        if origin is frozenset:
            return self._set(form, get_args(hint)[0], at)
        if origin is tuple:
            (item, _) = get_args(hint)
            return tuple(
                self.read(entry, item, f"{at}[{position}]")
                for position, entry in enumerate(_list_of(form, at))
            )
        if origin is Mapping:
            return self._mapping(form, hint, at)
        if isinstance(hint, type) and issubclass(hint, Enum):
            member = _member(hint, form)
            if member is None:
                raise FormError(at, f"is no {hint.__name__}: {form!r}")
            return member
        if hint is datetime.date:
            return _date(form, at)
        if hint is Fraction:
            return self._fraction(form, at)
        # JSON writes a whole float as one, but a reader may not keep it so.
        if hint is float:
            if type(form) is not float and type(form) is not int:
                raise FormError(at, f"needs a number: {form!r}")
            return float(form)
        if hint is bool or hint is int or hint is str:
            # A bool is an int to Python, never to a field of either.
            if type(form) is not hint:
                article = "an" if hint is int else "a"
                raise FormError(
                    at, f"needs {article} {hint.__name__}: {form!r}"
                )
            return form
        if isinstance(hint, type) and is_dataclass(hint):
            found = _fields(form, at, _written_names(hint))
            return self._dataclass(found, hint, at)

        raise TypeError(f"no written form for {hint!r} at {at}")

    def _dataclass(self, found: dict[str, Json], cls: type, at: str) -> object:
        """The dataclass the fields give, an inline one's from among them."""

        read: dict[str, object] = {}
        for field in _fields_of(cls):
            path = _joined(at, field.name)
            if field.inline:
                read[field.name] = self._dataclass(found, field.hint, at)
            elif field.named:
                read[field.name] = self._named(found[field.name], path)
            else:
                read[field.name] = self.read(
                    found[field.name], field.hint, path
                )

        # A record's constructor refuses fields that disagree, such as a
        # cue's form and its event, which no one field's type can.
        try:
            return cls(**read)
        except ValueError as error:
            raise FormError(at, f"is no {cls.__name__}: {error}") from error

    def _value(self, form: Json, at: str) -> ValueClass:
        """The value a written form gives, through the class of its tag."""

        if not isinstance(form, dict) or form.keys() != {"class", "payload"}:
            raise FormError(at, f"is not a value: {form!r}")
        tag, payload = form["class"], form["payload"]
        if not isinstance(tag, str) or not isinstance(payload, str):
            raise FormError(at, f"is not a value: {form!r}")
        if tag not in self._values:
            raise FormError(at, f"has no value class of tag {tag!r}")

        # A class builds a value of any payload, valid or not, so it is asked.
        value = read_stored(self._values[tag], payload)
        if value is None or not value.is_valid():
            raise FormError(at, f"is no valid {tag}: {payload!r}")

        return value

    def _contested(self, form: Json, at: str) -> Contested:
        """The conflict a written form gives, values through their classes."""

        if (
            not isinstance(form, dict)
            or form.keys() != {"class", "a", "b"}
            or form["class"] != Contested.tag
        ):
            raise FormError(at, f"is not a conflict: {form!r}")

        return Contested(
            self._value(form["a"], _joined(at, "a")),
            self._value(form["b"], _joined(at, "b")),
        )

    def _fraction(self, form: Json, at: str) -> Fraction:
        """The fraction its numerator and denominator give, as written."""

        found = _fields(form, at, ("numerator", "denominator"))
        numerator = self.read(found["numerator"], int, _joined(at, "numerator"))
        denominator = self.read(
            found["denominator"], int, _joined(at, "denominator")
        )
        assert isinstance(numerator, int) and isinstance(denominator, int)
        if denominator <= 0:
            raise FormError(at, f"needs a positive denominator: {form!r}")
        # Written only in lowest terms, so another spelling is no file's.
        fraction = Fraction(numerator, denominator)
        if fraction.denominator != denominator:
            raise FormError(at, f"is not in lowest terms: {form!r}")

        return fraction

    def _named(self, form: Json, at: str) -> Enum:
        """The member its enumeration's name and its value give."""

        found = _fields(form, at, ("enumeration", "value"))
        name_at = _joined(at, "enumeration")
        name = self.read(found["enumeration"], str, name_at)
        assert isinstance(name, str), name
        if name not in self._enumerations:
            raise FormError(name_at, f"names no known enumeration: {name!r}")
        member = _member(self._enumerations[name], found["value"])
        if member is None:
            raise FormError(
                _joined(at, "value"), f"is no {name}: {found['value']!r}"
            )

        return member

    def _set(self, form: Json, item: Any, at: str) -> frozenset[object]:
        """The set the list gives, which names no member twice."""

        members = [
            self.read(entry, item, f"{at}[{position}]")
            for position, entry in enumerate(_list_of(form, at))
        ]
        found = frozenset(members)
        # A repeat would be read as a smaller set than was written.
        if len(found) != len(members):
            raise FormError(at, f"holds a member twice: {form!r}")

        return found

    def _mapping(self, form: Json, hint: Any, at: str) -> object:
        """The mapping: an object keyed by id, else a list of key and value."""

        key, item = get_args(hint)
        if key is NodeId:
            if not isinstance(form, dict):
                raise FormError(at, f"needs an object, not {form!r}")
            pairs = [
                (
                    self.read(name, key, at),
                    self.read(entry, item, f"{at}.{name}"),
                )
                for name, entry in form.items()
            ]
        else:
            pairs = []
            for position, entry in enumerate(_list_of(form, at)):
                if not isinstance(entry, list) or len(entry) != 2:
                    raise FormError(
                        f"{at}[{position}]",
                        f"needs a key and a value: {entry!r}",
                    )
                pairs.append(
                    (
                        self.read(entry[0], key, f"{at}[{position}][0]"),
                        self.read(entry[1], item, f"{at}[{position}][1]"),
                    )
                )

        return dict(pairs)

    def _union(self, form: Json, arms: tuple[Any, ...], at: str) -> object:
        """The form read as the one arm of the union its shape fits."""

        if form is None and type(None) in arms:
            return None
        fitting = [
            arm for arm in arms if arm is not type(None) and _fits(form, arm)
        ]
        if len(fitting) != 1:
            raise FormError(at, f"fits none of its types: {form!r}")

        return self.read(form, fitting[0], at)


def _fields(form: Json, at: str, names: tuple[str, ...]) -> dict[str, Json]:
    """The object's fields, which must be exactly those named."""

    if not isinstance(form, dict):
        raise FormError(at, f"needs an object, not {form!r}")
    missing = [name for name in names if name not in form]
    if missing:
        raise FormError(_joined(at, missing[0]), "is missing")
    unknown = [name for name in form if name not in names]
    if unknown:
        raise FormError(_joined(at, unknown[0]), "is not a field")

    return dict(form)


def _list_of(form: Json, at: str) -> list[Json]:
    """The form, which must be a list."""

    if not isinstance(form, list):
        raise FormError(at, f"needs a list, not {form!r}")

    return form


def _date(form: Json, at: str) -> datetime.date:
    """The date an ISO string gives."""

    date = _iso_date(form) if isinstance(form, str) else None
    if date is None:
        raise FormError(at, f"needs an ISO date: {form!r}")

    return date


def _iso_date(text: str) -> datetime.date | None:
    """The real day the string spells as written; None if it spells none."""

    try:
        date = datetime.date.fromisoformat(text)
    except ValueError:
        return None

    # As written, never another ISO spelling such as 20220501.
    return date if date.isoformat() == text else None


def _fits(form: Json, hint: Any) -> bool:
    """Whether the form has the JSON shape the hint is written in."""

    origin = get_origin(hint)
    if isinstance(hint, NewType):
        return _fits(form, hint.__supertype__)
    if origin is tuple or origin is frozenset:
        return isinstance(form, list)
    if origin is Mapping:
        return isinstance(form, dict if get_args(hint)[0] is NodeId else list)
    if hint is ValueClass or hint is Fraction or is_dataclass(hint):
        return isinstance(form, dict)
    if isinstance(hint, type) and issubclass(hint, Enum):
        return _member(hint, form) is not None
    if hint is datetime.date or hint is str:
        return isinstance(form, str)
    if hint is int:
        return type(form) is int
    if hint is float:
        return type(form) is float or type(form) is int
    if hint is bool:
        return type(form) is bool

    return False


def _by_tag_then_payload(form: dict[str, Json]) -> tuple[str, str]:
    """Where a written value goes in a set: by its class tag, then payload."""

    return str(form["class"]), str(form["payload"])


def _member[E: Enum](enum: type[E], form: Json) -> E | None:
    """The member the form is the value of; None if it is of none."""

    for member in enum:
        if member.value == form:
            return member

    return None


def _joined(at: str, name: str) -> str:
    """The path of the named field inside the one at `at`."""

    return f"{at}.{name}" if at else name


# Kept per class: every value and record of the class asks the same.
@cache
def _fields_of(cls: type) -> tuple[_Field, ...]:
    """The fields the class's init takes, in declared order."""

    hints = get_type_hints(cls)

    return tuple(
        _Field(
            field.name,
            hints[field.name],
            inline=bool(field.metadata.get("inline")),
            named=hints[field.name] is Enum,
        )
        for field in fields(cls)
        if field.init
    )


@cache
def _written_names(cls: type) -> tuple[str, ...]:
    """The names the class's form holds, an inline field's in its place."""

    names: list[str] = []
    for field in _fields_of(cls):
        if not field.inline:
            names.append(field.name)
        elif isinstance(field.hint, type) and is_dataclass(field.hint):
            names.extend(_written_names(field.hint))
        else:
            raise TypeError(
                f"no written form for inline {cls.__name__}.{field.name}: "
                "not a dataclass"
            )
    # An inline field's name would hide another's.
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise TypeError(
            f"no written form for {cls.__name__}: {repeated[0]} written twice"
        )

    return tuple(names)
