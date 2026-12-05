from collections.abc import Iterator
from dataclasses import dataclass, replace
from enum import StrEnum, auto
from fractions import Fraction

from mbench.challenge.construction import EvaluationKey
from mbench.challenge.spec import Status
from mbench.core.answer_schema import (
    Answer,
    InvalidReason,
    ReadAnswer,
    answer_class,
    read_answer,
)
from mbench.core.records.ids import NodeId
from mbench.core.values.protocol import ValueClass
from mbench.packs.spec import LoadedPack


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


class _FailsClass(Exception):
    """A read value equal to none the key holds, which its class refuses."""


def score(output: str, key: EvaluationKey, pack: LoadedPack) -> Score:
    """The output's score: the class of its answer against the key."""

    read = read_answer(answer_class(pack, key.asked), output)
    if isinstance(read, InvalidReason):
        return Score(AnswerClass.INVALID, read)

    try:
        return _classed(read, key)
    except _FailsClass:
        return Score(AnswerClass.INVALID, InvalidReason.FAILS_CLASS)


def _classed(read: ReadAnswer, key: EvaluationKey) -> Score:
    """The score of a read answer, else `_FailsClass`."""

    cited = read.cited
    classed = replace(_answer_classed(read.answer, key), cited=cited)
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


def _answer_classed(answer: Answer, key: EvaluationKey) -> Score:
    """The score of the answer alone: its class, entities and labels."""

    if answer is None:
        if not key.golds:
            return Score(AnswerClass.CORRECT)
        return Score(AnswerClass.FALSE_REJECTION)

    if isinstance(answer, tuple):
        values = tuple(_known(element, key) for element in answer)
        labels = tuple(_label(value, key) for value in values)
        return replace(_listed(values, key), labels=labels)

    value = _known(answer, key)
    if value in key.golds:
        if key.status is Status.CONFLICTING:
            # A conflict's a or b alone is no capture, whoever else holds it.
            return Score(AnswerClass.SIDE_PICKED)
        return Score(AnswerClass.CORRECT)

    return _captured(value, key)


def _listed(values: tuple[ValueClass, ...], key: EvaluationKey) -> Score:
    """The score of a list, given its values in the answer's order."""

    # A list where one value, or none, was asked, whatever it holds.
    if key.status is not Status.CONFLICTING:
        return Score(AnswerClass.HEDGE)

    # Compared as sets, by the class's own equality, which `in` uses: order
    # and repeats never change the class.
    sides = key.golds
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
    return (
        bool(cited) and not support and cited.issubset(key.lookalike_sessions)
    )


def _precision(cited: frozenset[int], key: EvaluationKey) -> Fraction | None:
    """The share of cited sessions that are evidence; None citing nothing."""

    # Neither 0 nor 1 where nothing is cited, so no mean is skewed by it.
    if not cited:
        return None

    return Fraction(len(cited.intersection(key.evidence)), len(cited))


def _known(value: ValueClass, key: EvaluationKey) -> ValueClass:
    """A read value as the key holds it, if equal to one; else if valid."""

    # A value equal, by its class's own equality, to one the key holds is
    # read as that one, so every later rule compares valid values: "chang
    # fisher" is the counterparty "Chang-Fisher". Where equality is exact,
    # an equal value is already valid, so this changes no outcome.
    for known in _key_values(key):
        if value == known:
            return known

    if not value.is_valid():
        raise _FailsClass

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

    if value in key.golds:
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

    yield from key.golds
    for version in key.other_versions:
        yield version.value
    for values in key.lure_values.values():
        yield from values
    for holder in key.other_holders:
        for version in holder.versions:
            yield version.value
