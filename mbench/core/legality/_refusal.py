from enum import StrEnum, auto, unique


@unique
class Refusal(StrEnum):
    """Why a command was refused, a stable code the refusals are counted by."""

    REFERENT_MISSING = auto()
    REFERENT_WRONG_TYPE = auto()
    GATE_FAILED = auto()
    NOT_LIVE = auto()
    ENDPOINT_MISSING = auto()
    ENDPOINT_WRONG_TYPE = auto()
    ENDPOINT_GATE_FAILED = auto()
    ENDPOINT_FILTER_FAILED = auto()
    PAIR_ALREADY_WRITTEN = auto()
    INVALID_VALUE = auto()
    UNTRUE_DISCLOSURE = auto()
    UNEQUAL_AUTHORITY = auto()
    SPEAKER_TWICE = auto()
    CONTESTED_VALUES_EQUAL = auto()
    CONTESTED_VALUE_IS_CURRENT = auto()
    NO_WRITER = auto()
    WRITER_GATE_FAILED = auto()
    NO_CONTESTABLE_FRAMING = auto()
    INITIATOR_NOT_SHARED = auto()
    PAIR_SEALED = auto()
    ENTITY_SEALED = auto()
    ANCHOR_SAME_ZONE = auto()
    UNCHANGED_VALUE = auto()
    IDENTIFIER_TAKEN = auto()
