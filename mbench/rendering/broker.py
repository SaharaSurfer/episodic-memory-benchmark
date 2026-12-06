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
