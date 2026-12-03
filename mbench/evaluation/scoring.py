import json
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum, auto

from mbench.challenge.construction import EvaluationKey
from mbench.core.values.protocol import ValueClass
from mbench.packs.spec import LoadedPack

# The keys of the answer form, its only ones.
_ANSWER = "answer"
_SESSIONS = "sessions"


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


class InvalidReason(StrEnum):
    """Which rule of the answer form an invalid output breaks."""

    # Not one JSON document, the whole text: nothing is extracted from it.
    NOT_JSON = auto()
    NOT_AN_OBJECT = auto()
    NOT_ANSWER_AND_SESSIONS = auto()
    # The answer is neither null nor one value.
    NOT_A_VALUE = auto()


@dataclass(frozen=True)
class Score:
    """How one output scored against its evaluation key."""

    answer_class: AnswerClass
    # Why the output is invalid; None for every other class.
    invalid_reason: InvalidReason | None = None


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
        answer = _answer(output)
    except _Invalid as invalid:
        return Score(AnswerClass.INVALID, invalid.reason)

    if answer is None:
        if key.gold is None:
            return Score(AnswerClass.CORRECT)
        return Score(AnswerClass.FALSE_REJECTION)

    value = _value(answer, key, pack)
    if value == key.gold:
        return Score(AnswerClass.CORRECT)

    return Score(AnswerClass.OTHER)


def _answer(output: str) -> Decimal | str | None:
    """The answer the output gives, if it has the answer form."""

    # Numbers are read straight to decimals, so `26.40` never is a float.
    try:
        document = json.loads(
            output,
            parse_float=Decimal,
            parse_int=Decimal,
            object_pairs_hook=_Object,
        )
    # Nesting deeper than the parser's recursion is no answer form either.
    except (json.JSONDecodeError, RecursionError):
        raise _Invalid(InvalidReason.NOT_JSON) from None

    # Whitespace around the document is no text around it: the parse skips
    # it.
    if not isinstance(document, _Object):
        raise _Invalid(InvalidReason.NOT_AN_OBJECT)
    # Sorted, not a set, so a key given twice is refused: the parser would
    # keep its last value, which no rule chooses.
    if sorted(name for name, _ in document) != [_ANSWER, _SESSIONS]:
        raise _Invalid(InvalidReason.NOT_ANSWER_AND_SESSIONS)

    answer = dict(document)[_ANSWER]
    if answer is not None and not isinstance(answer, Decimal | str):
        raise _Invalid(InvalidReason.NOT_A_VALUE)

    return answer


def _value(
    payload: Decimal | str, key: EvaluationKey, pack: LoadedPack
) -> ValueClass:
    """The answer as a value of the class the key's asked pair holds."""

    # Two types may share a relation's name, so the class is found by both.
    entity_type = pack.entity_types[key.asked.type]
    cls = entity_type.relations[key.asked.relation]

    return cls(payload)  # type: ignore[call-arg]
