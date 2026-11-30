from enum import StrEnum, auto


class RecipeName(StrEnum):
    """Which recipe an injection follows, as the evaluation key records it."""

    TOP_UP = auto()
    CONFLICT = auto()
    LURE = auto()
    LURE_FAR_HOLDER = auto()
    LURE_FRESH_HOLDER = auto()
    LURE_UPDATE = auto()
    # Only ever a decoy: one fresh value two sources both disclose.
    AGREEING_DECOY = auto()


# The recipes injecting more than one command, each mirroring its own step.
MULTI_STEP = frozenset({RecipeName.LURE_FRESH_HOLDER})
