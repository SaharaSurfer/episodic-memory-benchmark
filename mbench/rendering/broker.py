from enum import StrEnum, auto


class RenderingFailure(StrEnum):
    """Why a turn failed the per-turn checks, a stable code."""

    # The reply isn't the response schema's object, or its text isn't one
    # line with a letter that doesn't open with a speaker's id and a colon.
    MALFORMED_TURN = auto()
    # A cited label isn't one of this session's disclosures.
    FOREIGN_CITATION = auto()
    # A cited label is one the plan gave another turn.
    DISCLOSURE_OFF_TURN = auto()
    # A cited value, or an anchor part where it must appear, isn't in the
    # turn exactly as the pack writes it.
    VALUE_NOT_VERBATIM = auto()
    # A label the plan gave this turn isn't cited.
    DISCLOSURE_UNSAID = auto()


class SoftFailure(StrEnum):
    """Why an accepted turn reads badly, a stable code that fails no task."""

    # The turn's first three words are an earlier opening of its speaker's
    # in the session.
    OPENING_REPEATED = auto()
    # A state turn holds a phrase of the hedge list.
    FACT_HEDGED = auto()
    # A state turn holds a question mark.
    FACT_ASKED = auto()
    # The turn repeats a value the other speaker stated earlier in the
    # session, as a whole word, though the fact isn't this turn's.
    VALUE_ECHOED = auto()
