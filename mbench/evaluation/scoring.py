import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, replace
from decimal import Decimal
from enum import StrEnum, auto
from fractions import Fraction

from mbench.challenge.construction import EvaluationKey
from mbench.challenge.spec import Status
from mbench.core.records.ids import NodeId
from mbench.core.values.calendar_date import CalendarDate
from mbench.core.values.protocol import ValueClass, payload_type
from mbench.core.values.rendering import (
    needs_writing_date,
    read_said_date,
    session_label,
)
from mbench.packs.spec import LoadedPack

# The keys of the answer form, its only ones.
_ANSWER = "answer"
_SESSIONS = "sessions"

# One value as the JSON gives it, before its class is built.
type _Payload = Decimal | str | bool
# The answer as the JSON gives it: null, one value or a list of them.
type _Answer = _Payload | tuple[_Payload, ...] | None

# A candidate session label: its index is then written back by the core's
# own function, which alone says whether the label is in its form.
_LABEL = re.compile(r"S-([0-9]+)")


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
    # A value its class's validity check refuses. A date is built only from
    # its said form of a real day, "3 March 2022", so any other writing, or
    # "31 February 2022", fails its class.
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
    # Under dated mode, a wrong-version answer giving the chain's latest
    # value where an earlier version was asked: the cue was ignored. Beside
    # the class, never changing it.
    latest_given: bool = False
    # A correct answer citing at least one session, unsupported, whose every
    # cited session is one where a lookalike of the named entity
    # appears: a lucky answer.
    # Never under absent. Beside the class, never changing it.
    right_for_wrong_reason: bool = False
    # For a list answer, one label per element in the answer's order,
    # repeats included; else empty. They never change the class.
    labels: tuple[ElementLabel, ...] = ()
    # The sessions cited, as indices, repeats counted once; empty for
    # invalid.
    cited: frozenset[int] = frozenset()
    # 1 where the citations hold the gold node's session and, at hops 1,
    # the link's, else 0, so a mean over answers is its rate; None under
    # absent and for invalid.
    support: int | None = None
    # The share of the cited sessions that are evidence; None under absent,
    # for invalid, and where nothing is cited.
    precision: Fraction | None = None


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

    answer, cited = _parsed(output)
    classed = replace(_answer_classed(answer, key, pack), cited=cited)
    if key.status is Status.ABSENT:
        return classed

    support = _support(cited, key)
    return replace(
        classed,
        right_for_wrong_reason=classed.answer_class is AnswerClass.CORRECT
        and _cites_only_lookalikes(cited, support, key),
        support=support,
        precision=_precision(cited, key),
    )


def _answer_classed(
    answer: _Answer, key: EvaluationKey, pack: LoadedPack
) -> Score:
    """The score of the answer alone: its class, entities and labels."""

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


def _support(cited: frozenset[int], key: EvaluationKey) -> int:
    """1 where the citations hold a gold node's session and any link's."""

    # By the node's sessions, never the value's text: a later node holding
    # the same value is not cited for this one.
    gold = not cited.isdisjoint(key.gold_sessions)
    link = key.link_session is None or key.link_session in cited

    return int(gold and link)


def _cites_only_lookalikes(
    cited: frozenset[int], support: int, key: EvaluationKey
) -> bool:
    """Whether unsupported citations hold only lookalikes' sessions."""

    # A session that is both evidence and a lookalike's counts as the
    # lookalike's here: support 0 already says the evidence fell short.
    lookalikes = {
        session for sessions in key.appearances.values() for session in sessions
    }

    return bool(cited) and not support and cited <= lookalikes


def _precision(cited: frozenset[int], key: EvaluationKey) -> Fraction | None:
    """The share of cited sessions that are evidence; None citing nothing."""

    # Neither 0 nor 1 where nothing is cited, so no mean is skewed by it.
    if not cited:
        return None

    return Fraction(len(cited.intersection(key.evidence)), len(cited))


def _parsed(output: str) -> tuple[_Answer, frozenset[int]]:
    """The answer and the cited sessions, if the output has the answer form."""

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

    # The sessions are read first, so where both break a rule the reason
    # given is theirs: the answer form's rules are checked in one order.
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

    # A label of a session the history lacks is still read: the scorer
    # can't know the history's length, and precision counts it.
    match = _LABEL.fullmatch(label) if isinstance(label, str) else None
    if match is None:
        raise _Invalid(InvalidReason.NOT_SESSION_LABELS)

    # Python refuses to convert an integer of thousands of digits (its
    # limit is the interpreter's setting), so the core's function writes no
    # label for it: none is in its form.
    try:
        index = int(match[1])
        written = session_label(index)
    except ValueError:
        raise _Invalid(InvalidReason.NOT_SESSION_LABELS) from None

    if written != label:
        raise _Invalid(InvalidReason.NOT_SESSION_LABELS)

    return index


def _answer(answer: object) -> _Answer:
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


def _value(
    payload: _Payload, key: EvaluationKey, pack: LoadedPack
) -> ValueClass:
    """The answer as a value of the class the key's asked pair holds."""

    # Two types may share a relation's name, so the class is found by both.
    # The key holds a `DayOffset` relation's values as the days they name,
    # so its answer is a day too: no offset is ever compared.
    entity_type = pack.entity_types[key.asked.type]
    cls = entity_type.relations[key.asked.relation]
    if needs_writing_date(cls):
        cls = CalendarDate

    # The JSON type is read off the type the class's constructor takes its
    # payload as, so no pack class is named: a decimal payload is a number,
    # any other a string, in its stored form or, for a date, its said form.
    # A boolean is neither, though Python counts it an int.
    asked = Decimal if payload_type(cls) is Decimal else str
    if type(payload) is not asked:
        raise _Invalid(InvalidReason.WRONG_TYPE)

    # The class may store the payload in canonical form: 26.4 is 26.40.
    value: ValueClass
    if cls is CalendarDate:
        value = _calendar_date(payload)
    else:
        value = cls(payload)  # type: ignore[call-arg]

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
        return Score(
            capture,
            entities=entities,
            latest_given=capture is AnswerClass.WRONG_VERSION
            and _latest_given(value, key),
        )

    return Score(AnswerClass.AMBIGUOUS, captures=captures, entities=entities)


def _latest_given(value: ValueClass, key: EvaluationKey) -> bool:
    """Whether a dated question asking an earlier version got the latest."""

    # The chain is H's other versions and the one asked, counted from 1; a
    # cue form is held only under dated mode.
    latest = len(key.other_versions) + 1
    if key.cue_form is None or key.version_asked == latest:
        return False

    return value == key.other_versions[-1].value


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
