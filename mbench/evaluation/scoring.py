import json
from collections.abc import Iterator
from dataclasses import dataclass, replace
from decimal import Decimal
from enum import StrEnum, auto

from mbench.challenge.construction import EvaluationKey
from mbench.challenge.spec import Status
from mbench.core.records.ids import NodeId
from mbench.core.values.protocol import ValueClass, payload_type
from mbench.packs.spec import LoadedPack

# The keys of the answer form, its only ones.
_ANSWER = "answer"
_SESSIONS = "sessions"

# One value as the JSON gives it, before its class is built.
type _Payload = Decimal | str | bool


class AnswerClass(StrEnum):
    """What an answer is, one per answer, in the order they are checked."""

    INVALID = auto()
    CORRECT = auto()
    FALSE_REJECTION = auto()
    HEDGE = auto()
    SIDE_PICKED = auto()
    OVER_INCLUSIVE = auto()
    AMBIGUOUS = auto()
    WRONG_VERSION = auto()
    LURE_CAPTURE = auto()
    OTHER_ENTITY = auto()
    OTHER = auto()


class ElementLabel(StrEnum):
    """Where in the key one element of a list answer comes from."""

    GOLD = auto()
    OTHER_VERSION = auto()
    LURE = auto()
    OTHER_ENTITY = auto()
    UNKNOWN = auto()


class InvalidReason(StrEnum):
    """Which rule of the answer form an invalid output breaks."""

    # Not one JSON document, the whole text: nothing is extracted from it.
    NOT_JSON = auto()
    # NaN or an infinity, anywhere in the document: no number at all.
    NOT_FINITE = auto()
    NOT_AN_OBJECT = auto()
    NOT_ANSWER_AND_SESSIONS = auto()
    # The answer is neither null, one value nor a list of values: an
    # object, or a list holding null, a list or an object.
    NOT_A_VALUE = auto()
    # A list of no values: "no answer" is null, its one form.
    EMPTY_LIST = auto()
    # A value of another JSON type than its class asks: a string for a
    # decimal class, a number for any other, a boolean for either.
    WRONG_TYPE = auto()
    # A value its class's validity check refuses.
    FAILS_CLASS = auto()


@dataclass(frozen=True)
class Score:
    """How one output scored against its evaluation key."""

    answer_class: AnswerClass
    # Why the output is invalid; None for every other class.
    invalid_reason: InvalidReason | None = None
    # For ambiguous, the capture classes the value belongs to; else empty.
    captures: frozenset[AnswerClass] = frozenset()
    # For lure capture, other entity and ambiguous, the lures and other
    # holders whose values matched; else empty.
    entities: frozenset[NodeId] = frozenset()
    # For a list answer, one label per element in the answer's order,
    # repeats included; else empty. They never change the class.
    labels: tuple[ElementLabel, ...] = ()


class _Invalid(Exception):
    """An output breaking a rule of the answer form."""

    def __init__(self, reason: InvalidReason) -> None:
        """Carry the rule broken."""

        super().__init__(reason.value)
        self.reason = reason


class _Object(tuple[tuple[str, object], ...]):
    """A JSON object as its pairs, so a key given twice stays visible."""


def score(output: str, key: EvaluationKey, pack: LoadedPack) -> Score:
    """The output's score: the class of its answer against the key."""

    try:
        return _classed(output, key, pack)
    except _Invalid as invalid:
        return Score(AnswerClass.INVALID, invalid.reason)


def _classed(output: str, key: EvaluationKey, pack: LoadedPack) -> Score:
    """The score of an output with the answer form, else `_Invalid`."""

    answer = _answer(output)
    if answer is None:
        if key.gold is None:
            return Score(AnswerClass.CORRECT)
        return Score(AnswerClass.FALSE_REJECTION)

    if isinstance(answer, tuple):
        values = tuple(_value(payload, key, pack) for payload in answer)
        labels = tuple(_label(value, key) for value in values)
        return replace(_listed(values, key), labels=labels)

    value = _value(answer, key, pack)
    if key.status is Status.CONFLICTING:
        # A conflict's a or b alone is no capture, whoever else holds it.
        if value in _sides(key):
            return Score(AnswerClass.SIDE_PICKED)
    elif value == key.gold:
        return Score(AnswerClass.CORRECT)

    return _captured(value, key)


def _listed(values: tuple[ValueClass, ...], key: EvaluationKey) -> Score:
    """The score of a list, given its values in the answer's order."""

    # A list where one value, or none, was asked, whatever it holds.
    if key.status is not Status.CONFLICTING:
        return Score(AnswerClass.HEDGE)

    # Compared as sets, by the class's own equality, which `in` uses: order
    # and repeats never change the class.
    sides = _sides(key)
    held = sum(side in values for side in sides)
    others = any(value not in sides for value in values)
    if held == len(sides):
        return Score(
            AnswerClass.OVER_INCLUSIVE if others else AnswerClass.CORRECT
        )
    if held and not others:
        return Score(AnswerClass.SIDE_PICKED)

    # One side beside values that are not the other, or neither side.
    return Score(AnswerClass.OTHER)


def _sides(key: EvaluationKey) -> frozenset[ValueClass]:
    """A conflicting key's gold: its two sides, a and b."""

    assert isinstance(key.gold, frozenset), key.gold
    return key.gold


def _answer(output: str) -> _Payload | tuple[_Payload, ...] | None:
    """The answer the output gives, if it has the answer form."""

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
    # Nesting deeper than the parser's recursion is no answer form either.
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

    answer = dict(document)[_ANSWER]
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


def _value(
    payload: _Payload, key: EvaluationKey, pack: LoadedPack
) -> ValueClass:
    """The answer as a value of the class the key's asked pair holds."""

    # Two types may share a relation's name, so the class is found by both.
    entity_type = pack.entity_types[key.asked.type]
    cls = entity_type.relations[key.asked.relation]

    # The JSON type is read off the type the class's constructor takes its
    # payload as, so no pack class is named: a decimal payload is a number,
    # any other a string in its stored form. A boolean is neither, though
    # Python counts it an int. A date payload is built here from the string
    # and so fails its class, until the said date form is parsed.
    asked = Decimal if payload_type(cls) is Decimal else str
    if type(payload) is not asked:
        raise _Invalid(InvalidReason.WRONG_TYPE)

    # The class may store the payload in canonical form: 26.4 is 26.40.
    value: ValueClass = cls(payload)  # type: ignore[call-arg]

    # A value equal, by its class's own equality, to one the key holds is
    # read as that one, so every later rule compares valid values: "chang
    # fisher" is the counterparty "Chang-Fisher". Where equality is exact,
    # an equal value is already valid, so this changes no outcome.
    for known in _key_values(key):
        if value == known:
            return known

    if not value.is_valid():
        raise _Invalid(InvalidReason.FAILS_CLASS)

    return value


@dataclass(frozen=True)
class _Holding:
    """What in the key, besides gold, holds one value."""

    other_version: bool
    lures: frozenset[NodeId]
    holders: frozenset[NodeId]


def _holding(value: ValueClass, key: EvaluationKey) -> _Holding:
    """Which of H's other versions, the lures and other holders hold it."""

    # Membership is by the class's own equality, which `in` uses.
    return _Holding(
        other_version=value
        in (version.value for version in key.other_versions),
        lures=frozenset(
            lure for lure, values in key.lure_values.items() if value in values
        ),
        holders=frozenset(
            holder.entity
            for holder in key.other_holders
            if value in (version.value for version in holder.versions)
        ),
    )


def _captured(value: ValueClass, key: EvaluationKey) -> Score:
    """The score of one value that is not gold, by what in the key holds it."""

    holding = _holding(value, key)
    entities = holding.lures | holding.holders

    captures = frozenset(
        capture
        for capture, held in (
            (AnswerClass.WRONG_VERSION, holding.other_version),
            (AnswerClass.LURE_CAPTURE, bool(holding.lures)),
            (AnswerClass.OTHER_ENTITY, bool(holding.holders)),
        )
        if held
    )
    if not captures:
        return Score(AnswerClass.OTHER)
    if len(captures) == 1:
        (capture,) = captures
        return Score(capture, entities=entities)

    return Score(AnswerClass.AMBIGUOUS, captures=captures, entities=entities)


def _label(value: ValueClass, key: EvaluationKey) -> ElementLabel:
    """One list element's origin: the first place in the key that holds it."""

    if value in _golds(key):
        return ElementLabel.GOLD

    holding = _holding(value, key)
    if holding.other_version:
        return ElementLabel.OTHER_VERSION
    if holding.lures:
        return ElementLabel.LURE
    if holding.holders:
        return ElementLabel.OTHER_ENTITY

    return ElementLabel.UNKNOWN


def _key_values(key: EvaluationKey) -> Iterator[ValueClass]:
    """Every value the key holds on the asked relation, gold first."""

    yield from _golds(key)
    for version in key.other_versions:
        yield version.value
    for values in key.lure_values.values():
        yield from values
    for holder in key.other_holders:
        for version in holder.versions:
            yield version.value


def _golds(key: EvaluationKey) -> tuple[ValueClass, ...]:
    """The key's gold as values: one, a conflict's two sides, or none."""

    if isinstance(key.gold, frozenset):
        return tuple(key.gold)
    if key.gold is None:
        return ()

    return (key.gold,)
