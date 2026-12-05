import json
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import StrEnum, auto

from mbench.core.values.calendar_date import CalendarDate
from mbench.core.values.protocol import ValueClass
from mbench.core.values.rendering import (
    compared_class,
    read_said_date,
    read_session_label,
    read_stored,
    said_date,
    session_label,
    stored_as_number,
)
from mbench.packs.spec import LoadedPack

# The keys of the answer schema, its only ones.
_ANSWER = "answer"
_SESSIONS = "sessions"

# The example a schema's descriptions write in the core's own wording, so a
# Subject is shown the very form the reader asks.
_EXAMPLE_DAY = date(2022, 3, 3)
_EXAMPLE_SESSION = 3

# One value as the JSON gives it, before its class is built.
type _Payload = Decimal | str | bool
# The answer as the JSON gives it: null, one value or a list of them.
type _Given = _Payload | tuple[_Payload, ...] | None

# The answer read: null, one value or a list's values in its order, repeats
# kept; each built in its class but never validated, but for a date, which
# is built only from its said form of a real day.
type Answer = ValueClass | tuple[ValueClass, ...] | None


@dataclass(frozen=True)
class AskedRelation:
    """The relation asked and the type holding it: the answer's class's key."""

    # Two types may share a relation's name, so the pack finds a class by
    # both.

    type: str
    relation: str


class InvalidReason(StrEnum):
    """Which rule of the answer schema an invalid output breaks."""

    # Not one JSON document, the whole text: nothing is extracted from it.
    NOT_JSON = auto()
    # NaN or an infinity, anywhere in the document: no number at all.
    NOT_FINITE = auto()
    NOT_AN_OBJECT = auto()
    NOT_ANSWER_AND_SESSIONS = auto()
    # The sessions are not a list of strings each a session label exactly
    # as the core writes it: "S-03", never "S-3", "s-03" or "3".
    NOT_SESSION_LABELS = auto()
    # The answer is neither null, one value nor a list of values: an
    # object, or a list holding null, a list or an object.
    NOT_A_VALUE = auto()
    # A list of no values: "no answer" is null, its one form.
    EMPTY_LIST = auto()
    # A value of another JSON type than its class asks: a string for a
    # decimal class, a number for any other, a boolean for either.
    WRONG_TYPE = auto()
    # A value its class's validity check refuses, which only a reader holding
    # the key can ask. A date is built only from its said form of a real day,
    # "3 March 2022", so any other writing, or "31 February 2022", fails its
    # class when it is read.
    FAILS_CLASS = auto()


@dataclass(frozen=True)
class ReadAnswer:
    """An output read against the answer schema: its answer and citations."""

    answer: Answer
    # The sessions cited, as indices, repeats counted once.
    cited: frozenset[int]


class _Invalid(Exception):
    """An output breaking a rule of the answer schema."""

    def __init__(self, reason: InvalidReason) -> None:
        """Carry the rule broken."""

        super().__init__(reason.value)
        self.reason = reason


class _Object(tuple[tuple[str, object], ...]):
    """A JSON object as its pairs, so a key given twice stays visible."""


def answer_class(pack: LoadedPack, asked: AskedRelation) -> type[ValueClass]:
    """The class an answer to the asked relation is read and compared in."""

    # A `DayOffset` relation's values are compared as the days they name, so
    # its answer is a day too: no offset is ever compared.
    entity_type = pack.entity_types[asked.type]

    return compared_class(entity_type.relations[asked.relation])


def answer_schema(cls: type[ValueClass]) -> dict[str, object]:
    """The JSON Schema an answer in the class must satisfy."""

    # Structure and JSON types only: providers enforce patterns and bounds
    # unequally, so every other rule is a description and the reader alone
    # enforces it. Nothing in it names the status, so it is the same under
    # every one.
    value = _value_schema(cls)
    sessions = {
        "type": "array",
        "items": {"type": "string"},
        "description": (
            "The ids of the conversations the answer comes from, each written"
            " exactly as the history writes it, as in"
            f' "{session_label(_EXAMPLE_SESSION)}".'
        ),
    }

    return {
        "type": "object",
        "properties": {
            _ANSWER: {
                # "No answer" is null, so a list holds at least one value.
                "anyOf": [
                    value,
                    {"type": "array", "items": value, "minItems": 1},
                    {"type": "null"},
                ]
            },
            _SESSIONS: sessions,
        },
        "required": [_ANSWER, _SESSIONS],
        "additionalProperties": False,
    }


def _value_schema(cls: type[ValueClass]) -> dict[str, object]:
    """The JSON Schema one value of the class must satisfy."""

    # The JSON type is the reader's: a number's stored form is a number,
    # any other a string.
    if stored_as_number(cls):
        return {"type": "number"}
    if cls is CalendarDate:
        return {
            "type": "string",
            "description": (
                "A date written exactly as the history writes dates, as in"
                f' "{said_date(_EXAMPLE_DAY)}".'
            ),
        }

    return {"type": "string"}


def read_answer(
    cls: type[ValueClass], output: str
) -> ReadAnswer | InvalidReason:
    """The output's answer in the class and its citations, else its fault."""

    try:
        answer, cited = _parsed(output)
        return ReadAnswer(_built(cls, answer), cited)
    except _Invalid as invalid:
        return invalid.reason


def _parsed(output: str) -> tuple[_Given, frozenset[int]]:
    """The answer and the cited sessions, if the output has the schema."""

    # Noted, not raised, so a text that is no JSON is refused as that first.
    non_finite: list[str] = []

    def held(constant: str) -> Decimal:
        """`NaN` or an infinity, noted to be refused once the parse is done."""

        non_finite.append(constant)
        return Decimal(constant)

    # Numbers are read straight to decimals, so `26.40` never is a float.
    try:
        document = json.loads(
            output,
            parse_float=Decimal,
            parse_int=Decimal,
            parse_constant=held,
            object_pairs_hook=_Object,
        )
    # Nesting deeper than the parser's recursion breaks the schema too.
    except (json.JSONDecodeError, RecursionError):
        raise _Invalid(InvalidReason.NOT_JSON) from None

    if non_finite:
        raise _Invalid(InvalidReason.NOT_FINITE)

    # Whitespace around the document is no text around it: the parse skips
    # it.
    if not isinstance(document, _Object):
        raise _Invalid(InvalidReason.NOT_AN_OBJECT)
    # Sorted, not a set, so a key given twice is refused: the parser would
    # keep its last value, which no rule chooses.
    if sorted(name for name, _ in document) != [_ANSWER, _SESSIONS]:
        raise _Invalid(InvalidReason.NOT_ANSWER_AND_SESSIONS)

    # The sessions are read first, so where both break a rule the reason
    # given is theirs: the answer schema's rules are checked in one order.
    fields = dict(document)
    cited = _cited(fields[_SESSIONS])

    return _answer(fields[_ANSWER]), cited


def _cited(sessions: object) -> frozenset[int]:
    """The sessions cited as indices, else `_Invalid`."""

    if not isinstance(sessions, list):
        raise _Invalid(InvalidReason.NOT_SESSION_LABELS)

    return frozenset(_session_index(label) for label in sessions)


def _session_index(label: object) -> int:
    """The index a session label names, else `_Invalid`."""

    # A label of a session the history lacks is still read: the reader
    # can't know the history's length, and precision counts it.
    index = read_session_label(label) if isinstance(label, str) else None
    if index is None:
        raise _Invalid(InvalidReason.NOT_SESSION_LABELS)

    return index


def _answer(answer: object) -> _Given:
    """The answer as the JSON gives it, if it is null or values."""

    if answer is None:
        return None
    if isinstance(answer, list):
        if not answer:
            raise _Invalid(InvalidReason.EMPTY_LIST)
        return tuple(_one_value(element) for element in answer)

    return _one_value(answer)


def _one_value(element: object) -> _Payload:
    """One value as the JSON gives it, else `_Invalid`."""

    # A boolean is one value, of a type no class asks: its type refuses it.
    # Null, a list and an object are no value.
    if not isinstance(element, Decimal | str | bool):
        raise _Invalid(InvalidReason.NOT_A_VALUE)

    return element


def _built(cls: type[ValueClass], answer: _Given) -> Answer:
    """The answer's values built in the class, in the answer's shape."""

    if answer is None:
        return None
    if isinstance(answer, tuple):
        return tuple(_value(cls, payload) for payload in answer)

    return _value(cls, answer)


def _value(cls: type[ValueClass], payload: _Payload) -> ValueClass:
    """One payload as a value of the class, built but not validated."""

    # The JSON type is read off the class's stored form, so no pack class is
    # named: a number's is a number, any other a string, in its stored form
    # or, for a date, its said form. A boolean is neither, though Python
    # counts it an int.
    asked = Decimal if stored_as_number(cls) else str
    if type(payload) is not asked:
        raise _Invalid(InvalidReason.WRONG_TYPE)

    if cls is CalendarDate:
        return _calendar_date(payload)

    # A string is read as given, and a decimal's string is always its
    # stored form: every payload of the asked JSON type reads back. The
    # class may store it in canonical form: 26.4 is 26.40.
    stored = read_stored(cls, str(payload))
    assert stored is not None, payload

    return stored


def _calendar_date(said: _Payload) -> CalendarDate:
    """The date an answer says in the core's date form, else `_Invalid`."""

    # The JSON type is checked first, so the payload is a string.
    assert isinstance(said, str), said

    # The core's date form is the one reference: a day written any other
    # way is no `CalendarDate`, as a day that doesn't exist is none.
    day = read_said_date(said)
    if day is None:
        raise _Invalid(InvalidReason.FAILS_CLASS)

    return CalendarDate(day)
