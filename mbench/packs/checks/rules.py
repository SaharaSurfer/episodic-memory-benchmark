from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum


class Check(Enum):
    """A structural rule a declared pack is checked against at load.

    Each mistake is reported by exactly one check, so a load error names the
    rule the author broke and no echo of it. A check that skips a case says
    which check owns it.
    """

    UNDECLARED_NAME = "a name resolves to nothing the pack declares"
    DISTINCT_TYPE_NAMES = (
        "type names are distinct, so a type's name finds one type block"
    )
    DISTINCT_INTENT_NAMES = (
        "intent names are distinct, so an intent's name finds one intent"
    )
    STEP_ACTION_TYPE_DECLARED = (
        "every event step names an ActionType some type block declares, so a"
        " misspelt name stops the load"
    )
    ONE_DECLARATION_PER_ROLE = (
        "an intent declares each role once, in its roles or by the one step"
        " creating it, so a role's name finds one entity"
    )
    PERSONA_FILE = (
        "each speaker's persona file exists, and each of its lines is one"
        " JSON object of exactly the string fields `name` and `text`"
    )
    ONE_RECIPE_PER_RELATION = (
        "an INIT sets each relation of its type once, a sampled one by its"
        " sampler; only entry statuses and moves set a status, and only on a"
        " type with a status relation"
    )
    NO_WRITER_ON_ANCHOR = (
        "no ActionType extends an anchor part, so an entity's name never"
        " changes"
    )
    NO_WRITER_ON_DERIVED = (
        "no ActionType extends a relation an INIT derives with `Copy` or"
        " `ByType`, so it never drifts from what it was derived from"
    )
    NO_WRITER_ON_DAY_OFFSET = (
        "no ActionType extends a relation of class `DayOffset`, so offsets"
        " written in one session compare as calendar days"
    )
    OWN_DATE_IS_A_DAY_OFFSET = (
        "a type's own date is a relation of class `DayOffset`, so it names"
        " the day its entity's events happen"
    )
    DISTINCT_ACTION_TYPE_NAMES = (
        "ActionType names are distinct and none is the core's `READ` or"
        " `CONTEST`, so a name finds one ActionType and the core's action"
        " types stay the core's"
    )
    DISTINCT_CLASS_TAGS = (
        "class tags are distinct across the pack's value classes and none is"
        " the core's `day_offset`, `calendar_date` or `contested`, so a tag"
        " finds one class and a saved value is read back through it"
    )
    VALUE_OF_EXACTLY_ITS_CLASS = (
        "every value the pack writes, in an inline `Choice` list, an INIT's"
        " `Fixed` value, `ByType` value or entry status, or a status move's"
        " `to`, and every class a `Range` or `Step` draws, is of exactly the"
        " class of the relation it lands on, and every pool member of exactly"
        " its pool's class, never a subclass, which may carry another tag;"
        " so a saved value is read back through its relation's class"
    )
    SAMPLER_READS_WHAT_IS_SET = (
        "a first-value sampler reads only relations its INIT fixes or draws"
        " earlier, never a derived one, and a step sampler only relations of"
        " its type, so every draw has what it reads"
    )
    POOL_OF_THE_RELATIONS_CLASS = (
        "every pool a sampler names, nested ones included, exists and holds"
        " the class of the relation the sampler draws"
    )
    BRANCH_FOR_EVERY_VALUE = (
        "a `ByValue`, first-value or step, has a branch for every value its"
        " read relation can hold by then, and never reads one drawn by a"
        " `Range` or a `Step`, nor, in a step sampler, one some ActionType"
        " extends, so no draw finds itself without a branch and a step meets"
        " the branch its entity's INIT chose"
    )
    STEP_ONLY_IN_STEP_SAMPLERS = (
        "a first-value sampler holds no `Step`, as a first draw has no"
        " current value to move from, and a step sampler draws from a `Range`"
        " only through a `Step`, so every next value is a move, not a jump"
    )
    FIRST_VALUE_ON_STEP_RANGE = (
        "every value a stepped relation starts at is a point of its `Step`'s"
        " range, so every step lands on a point and a value at an end moves"
        " only inwards"
    )
    OCCASION_STATED = (
        "`started_by` names a declared speaker, and the occasion is not empty"
        " or blank, so the broker's first turn and ending have a speaker to"
        " give them and a reason to talk"
    )
    PERSONA_NAMED_LIKE_A_VALUE = (
        "no persona is named, case aside, as any value of a pool or an inline"
        " `Choice` list is said, so a greeting can't read as a fact"
    )
    WORDING_COMPLETE = (
        "every ActionType has a verb with a `{referent}` slot; every relation"
        " that isn't one of its type's anchor parts a noun phrase; every"
        " relation of a pack class a render hint; every type a noun and a"
        " mention template whose slots are exactly its anchor parts; every"
        " type with an INIT an INIT phrase, and every status a move writes a"
        " status phrase, each with exactly one `{referent}` slot; every"
        " structural link a link phrase; every actor and every document"
        " source a noun, and no speaker source one, so every fact and event"
        " can be put into words; and at least one render example, so the"
        " broker's prompt shows an exact form to copy"
    )
    ANCHOR_ON_EVERY_TYPE = (
        "every type has an anchor, so an entity of it can always be named"
    )
    WINDOW_WELL_FORMED = (
        "a step has both a window `after=(min, max)` and its `then=`, or"
        " neither; a window has `1 <= min <= max`, as no window already means"
        " the previous step's session; an ETA comes only with a window; an"
        " intent's first step has none, having no step to count from; and a"
        " step inside a `one_of` alternative has none, as its `one_of`"
        " carries it"
    )
    ONE_OF_WELL_FORMED = (
        "a `one_of` has at least one alternative, each of at least one step"
        " and a weight of at least 1, so the draw always has a step group to"
        " draw by weight"
    )
    CREATED_BEFORE_USE = (
        "a step uses a role the intent creates only after an earlier step"
        " creates it, in at least one alternative of a `one_of` it follows,"
        " so a role is never used before its entity can exist"
    )
    ETA_READS_A_DAY_OFFSET = (
        "an ETA bound read `from_value` names a `DayOffset` relation of the"
        " step's referent, so the bound is a number of days an entity the"
        " step acts on holds"
    )
    DATES_CAN_BE_MET = (
        "each windowed step's ETA can be met when every session is at least"
        " a day after the one before and the step is placed where scenario"
        " generation may have to run it: a `FORCE` step at its window's last"
        " session, a `DROP` step at its first; only the bounds that exist"
        " count, and a `from_value` bound, unknown at load, adds none; so no"
        " arc is undatable by construction"
    )
    EACH_ROLE_HAS_A_TYPE = (
        "an `Each` role names its type, as only an `Existing` role may leave"
        " it open, so every step over it fits each entity it expands to"
    )
    ENDPOINT_FILTER_NAMEABLE = (
        "every link of an INIT step names its role's filter or opts out with"
        " `unchecked`, and a named filter refers to no other role (`of`) and"
        " is not an `Each` role's, as the command stores no bindings"
    )
    LIVE_CAP_RANGE_WELL_FORMED = (
        "a live cap's range has `1 <= lo <= hi`, so every cap drawn is a"
        " number of entities and lets at least one of its type live"
    )
    IDLE_RANGE_WELL_FORMED = (
        "the idle range has `1 <= lo <= hi`, so it holds a gap a session can"
        " take, every session being at least a day after the one before"
    )
    STEP_FITS_ACTION_TYPE = (
        "every event step fits its ActionType: an `InitStep` names an INIT"
        " and a `MutateStep` a MUTATE; the referent is a role of the"
        " ActionType's type, which a role open to `ANY` has only if its filter"
        " fixes it; and each link an `InitStep` names is one its type"
        " declares, to a role of a type the link may point at"
    )
    NO_PAIR_WRITTEN_TWICE = (
        "no step group writes one (role, relation) pair twice, in any choice"
        " of its alternatives: an INIT writes every relation of its type on"
        " the role it creates, a MUTATE its relation on its referent; two"
        " roles are two entities, and a step over an `Each` role writes once"
        " per entity; so no intent is refused every time for writing a pair"
        " twice in one session"
    )
    ONE_OF_HAS_A_WALKABLE_ALTERNATIVE = (
        "every `one_of` has an alternative the status walk gets through: the"
        " intent's steps walked in order, a role holds the statuses its filter"
        " allows (`live` its type's non-terminal ones, no condition all) or"
        " the entry status of the INIT creating it, each status a gate admits"
        " must meet them, and a status move then sets its target; so no"
        " decision step is dead by construction"
    )
    EVERY_GRID_CELL_BUILDABLE = (
        "some pair of sources, or one document twice, has equal authority,"
        " and some value relation's MUTATE has a framing whose source is not"
        " the owner's speaker, so a conflict has two sources to come from and"
        " a value to contest; judged only in a pack with a behaviour block"
    )
    EVERY_ACTION_TYPE_USED = (
        "every ActionType appears in some intent's event step, an"
        " alternative's included, so every ActionType can occur; judged only"
        " in a pack with a behaviour block"
    )
    DECOY_WEIGHT_WELL_FORMED = (
        "every decoy weight is a finite number of at least 0, so the decoy"
        " mix can be drawn by weight"
    )
    CONFLICT_WEIGHT_WELL_FORMED = (
        "the conflict weight is a share between 0 and 1, so the double"
        " disclosure decoy slots can be split between conflicts and agreeing"
        " double disclosures by it; judged only in a pack with decoy weights"
    )
    MULTI_STEP_RECIPE_WEIGHTED = (
        "every multi-step recipe in the decoy mix has a nonzero weight, a"
        " missing one weighing 0, so no shape of several injected commands"
        " appears only around the target; judged only in a pack with decoy"
        " weights"
    )
    # A warning, not an error: a pack may leave a type out of the world on
    # purpose.
    INIT_ON_EVERY_TYPE = (
        "every type has an INIT; one with none never exists in an empty world"
    )
    # A warning: the pack still loads, and challenge construction never
    # fills the recipe for the binding type, nor injects the MUTATE.
    INJECTION_SHAPE_OCCURS = (
        "every lure recipe's shape for a binding type, its INIT steps with"
        " their links, occurs in some intent as the start of an arc, with no"
        " other step of its step group and with a forced tail the recipe can"
        " carry; and every MUTATE ActionType has a step whose earlier and"
        " same-group steps all act on its entity, one alternative of a"
        " `one_of` sufficing; so no injection has a shape the backbone never"
        " makes; a recipe with none is disabled for the binding type, and a"
        " MUTATE with none is never injected; judged only in a pack with a"
        " behaviour block"
    )
    # A warning: a pack may keep a live status with no way out on purpose.
    STATUS_REACHES_TERMINAL = (
        "every status reachable, by the status moves the status walk makes,"
        " from the entry status of an INIT step it gets through reaches a"
        " terminal one; a status with no way out fills its type's live cap"
    )


@dataclass(frozen=True)
class Failure:
    """One broken rule, with the names that break it."""

    check: Check
    # The dangling or offending names, each after the name it hangs on.
    names: tuple[str, ...]

    def __str__(self) -> str:
        """The rule's name and wording, then the names breaking it."""

        return (
            f"{self.check.name} ({self.check.value}): {', '.join(self.names)}"
        )


class PackLoadError(ValueError):
    """A declared pack breaks its rules; carries every failure found."""

    def __init__(self, failures: Iterable[Failure]) -> None:
        """Hold the failures and list them in the message."""

        self.failures = tuple(failures)

        lines = [f"- {failure}" for failure in self.failures]
        # No "pack" in front: a declared pack has no name, so whoever knows it
        # puts "pack '<name>'" before this.
        super().__init__("fails its load checks:\n" + "\n".join(lines))

    @property
    def checks(self) -> frozenset[Check]:
        """The rules the pack breaks."""

        return frozenset(failure.check for failure in self.failures)


class PackLoadWarning(UserWarning):
    """A declared pack differs from the usual shape; it still loads."""

    def __init__(self, failure: Failure) -> None:
        """Hold the unkept rule and its names, and state both."""

        self.failure = failure

        super().__init__(str(failure))
