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
    # A decoy, or a lure besides the lure itself, makes an entity whose
    # anchor is not far from the named entity's, the holder's or a
    # lookalike's.
    ANCHOR_TOO_CLOSE = auto()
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
    """Why a drawn target was placed anew, or given up for the next one."""

    # A step of the target's placement found no point, so the whole target
    # is placed anew: a restart.
    PLACEMENT_FAILED = auto()
    # The target's placement failed on its last restart too.
    NO_RESTART_LEFT = auto()
    # Under absent, every near edit of the named entity's anchor names an
    # entity or has a lookalike that is no counted lure, on G_noisy: one was
    # legal on G_base, or the filter would have refused the candidate.
    NO_LEGAL_PERTURBATION = auto()
    # Under dated mode, no form of the cue picks out exactly the session of
    # the version asked.
    NO_CUE_FORM = auto()


class NearEditFailure(StrEnum):
    """Why a lure's near edit of the named entity's anchor was replaced."""

    # A value the INIT fixes moved the anchor out of the near zone.
    NOT_NEAR = auto()
    # The anchor lands on an entity of the type: in its same zone.
    SAME_ZONE = auto()
    # No slot point took the lure: the factory could make none, or a check
    # refused each, the lure's or its forced tail's.
    UNPLACED = auto()
    # The lure's forced tail, as drawn, needs a slot of a kind the budget has
    # none left of.
    NO_SLOT_LEFT = auto()


class FarHolderFailure(StrEnum):
    """Why a lure's far holder was replaced, or given up for a fresh one."""

    # Named apart from a near edit's reasons, which share the binding level.
    # No slot point took the lure on the holder: the factory could make
    # none, or a check refused each, the lure's or its forced tail's.
    HOLDER_UNPLACED = auto()
    # The lure's forced tail, as drawn, needs a slot of a kind the budget has
    # none left of.
    HOLDER_NO_SLOT_LEFT = auto()
    # No far holder tried took the lure, so it is made with a fresh holder.
    FELL_BACK_TO_FRESH_HOLDER = auto()


class LureUpdateFailure(StrEnum):
    """Why a lure was built anew: the update drawn for it found no point."""

    # No slot point took the update. Named apart from a near edit's
    # reasons, which share the binding level.
    UPDATE_UNPLACED = auto()
    # The lure's forced tail left no update slot for it.
    NO_UPDATE_SLOT = auto()


class DecoyFailure(StrEnum):
    """Why a decoy's far binding was replaced, or its slot left empty."""

    # No far entity holds a pair the decoy's entry may be placed on.
    NO_FAR_BINDING = auto()
    # No slot point took the decoy on the binding: the factory could make
    # none, or a check refused each, its own or its forced tail's. Named
    # apart from a near edit's reasons, which share the binding level.
    DECOY_UNPLACED = auto()
    # It would touch an entity within one structural hop of the named
    # entity's path or a lookalike's.
    NEAR_A_PATH = auto()
    # An entity it makes has an anchor in the near or same zone of the named
    # entity's, the holder's or a lookalike's.
    ANCHOR_TOO_CLOSE = auto()
    # No far entity of the asked type took a conflict on the asked relation,
    # so the decoy conflict tries any far pair that isn't a once relation.
    FELL_TO_ANY_FAR_PAIR = auto()
    # No far pair took the decoy conflict, so its slot holds an agreeing
    # double disclosure.
    FELL_BACK_TO_AGREEING = auto()
