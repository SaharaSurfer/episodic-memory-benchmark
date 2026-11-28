from enum import StrEnum, auto


class PlacementRefusal(StrEnum):
    """Why placing an injected step was refused: one reason per check."""

    # The sampler had no session meeting the step's declared constraints.
    NO_LEGAL_SESSION = auto()
    # The core's predicate, on the registry at the step's slot point.
    PREDICATE = auto()
    # The predicate's anchor uniqueness: an anchor in another's zone.
    ANCHOR_SAME_ZONE = auto()
    # The predicate's identifier uniqueness: a scoped identifier held.
    IDENTIFIER_TAKEN = auto()
    # A later command, base or injected, would be illegal or store an
    # untrue disclosure.
    DOWNSTREAM_REPLAY = auto()
    # The merged log's sessions could no longer be dated to meet its bounds.
    DATE_INFEASIBLE = auto()
