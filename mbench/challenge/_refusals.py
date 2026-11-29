from enum import StrEnum, auto


class PlacementRefusal(StrEnum):
    """Why placing an injected step was refused: one reason per check."""

    # The sampler had no session meeting the step's declared constraints.
    NO_LEGAL_SESSION = auto()
    # A backbone READ of the pair would fall between the step and the pair's
    # next write, so what it disclosed would no longer be current.
    READ_WINDOW = auto()
    # The core's predicate, on the registry at the step's slot point.
    PREDICATE = auto()
    # The predicate's anchor uniqueness: an anchor in another's zone.
    ANCHOR_SAME_ZONE = auto()
    # The predicate's identifier uniqueness: a scoped identifier held.
    IDENTIFIER_TAKEN = auto()
    # The factory had no value left off the step's avoid-list.
    EXCLUSION_LIST_EMPTY = auto()
    # A later command, base or injected, would be illegal or store an
    # untrue disclosure.
    DOWNSTREAM_REPLAY = auto()
    # The merged log's sessions could no longer be dated to meet its bounds.
    DATE_INFEASIBLE = auto()


class TargetFailure(StrEnum):
    """Why a drawn target was given up after placement, for the next one."""

    # Under absent, every near edit of the named entity's anchor names an
    # entity or has a lookalike that is no counted lure.
    NO_LEGAL_PERTURBATION = auto()
