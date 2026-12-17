from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from enum import Enum, StrEnum, auto
from functools import cached_property
from typing import Any

from mbench.core.recipes import RecipeName
from mbench.core.records.frozen import freeze, freeze_fields, freeze_nested
from mbench.core.records.ids import NodeId
from mbench.core.values.calendar_date import CalendarDate
from mbench.core.values.contested import Contested
from mbench.core.values.day_offset import DayOffset
from mbench.core.values.protocol import ValueClass, has_zones
from mbench.core.values.samplers import Block

type Gate = Mapping[str, frozenset[ValueClass]]
type Transition = tuple[ValueClass, ValueClass]


@dataclass(frozen=True)
class Pool[V: ValueClass]:
    """A list of values of one class, samplers name it by its key."""

    cls: type[V]
    members: tuple[V, ...]


@dataclass(frozen=True)
class EntityType:
    """A type of entity: its relations, anchor and terminal statuses."""

    name: str
    relations: Mapping[str, type[ValueClass]]
    # The relation holding the status, a type without one is
    # live once it exists.
    status: str | None = None
    terminal: frozenset[ValueClass] = frozenset()
    # Per link, the types it may point at: one target, set by the INIT.
    links: Mapping[str, frozenset[str]] = field(default_factory=dict)
    # The relations said to name an entity in words, no two entities of the
    # type may hold them all in one same zone. Empty for a type never named.
    anchor: tuple[str, ...] = ()
    # Whether a question may name an entity of the type, apart from anchoring
    # it: a type may be anchored so a hop can mention it, yet never named.
    nameable: bool = False
    # The relations whose value a question may ask.
    askable: frozenset[str] = frozenset()
    # The relation dating its entity's events apart from the session saying
    # them, which a cue's session could then put another version beside;
    # none for a type without one.
    own_date: str | None = None

    def __post_init__(self) -> None:
        """Hold the tables read-only, refuse names it lacks or can't check."""

        freeze_fields(self)
        object.__setattr__(self, "terminal", frozenset(self.terminal))
        object.__setattr__(self, "askable", frozenset(self.askable))

        strays = set(self.anchor) - self.relations.keys()
        if strays:
            raise ValueError(
                f"{self.name} anchors on relations it lacks: {sorted(strays)}"
            )

        lacking = self.askable - self.relations.keys()
        if lacking:
            raise ValueError(
                f"{self.name} asks relations it lacks: {sorted(lacking)}"
            )
        if self.own_date is not None and self.own_date not in self.relations:
            raise ValueError(
                f"{self.name} is dated by a relation it lacks: {self.own_date}"
            )

        # A named entity's anchor must tell lookalikes from one entity, which
        # takes zones. A type never named compares its anchor by equality.
        unzoned = [
            part
            for part in self.anchor
            if self.nameable and not has_zones(self.relations[part])
        ]
        if unzoned:
            raise ValueError(
                f"{self.name} is nameable, but its anchor parts {unzoned}"
                " have no zones"
            )


@dataclass(frozen=True)
class Copy:
    """A first value copied from the entity one of the INIT's links reaches."""

    via: str
    relation: str


@dataclass(frozen=True)
class ByType:
    """A first value chosen by the type of the entity a link reaches."""

    via: str
    values: Mapping[str, ValueClass]

    def __post_init__(self) -> None:
        """Hold the values read-only."""

        freeze_fields(self)


@dataclass(frozen=True)
class CopyLink:
    """A structural link copied from the entity a link of the INIT reaches."""

    via: str
    link: str


@dataclass(frozen=True)
class InitAction:
    """An ActionType that creates an entity of its referent type."""

    name: str
    referent_type: str
    # The links the command names, each with the gate its endpoint must pass.
    links: Mapping[str, Gate] = field(default_factory=dict)
    # The values the INIT itself sets, never chosen per command. Its entry
    # status is one: for variety a pack adds another INIT.
    fixes: Mapping[str, ValueClass] = field(default_factory=dict)
    # The values computed from the linked entities when the INIT is decided,
    # so a command never carries them.
    derives: Mapping[str, Copy | ByType] = field(default_factory=dict)
    # The links computed the same way, which a command does not name.
    copied_links: Mapping[str, CopyLink] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Hold the links, their gates and the INIT's recipe read-only."""

        freeze_fields(self)


@dataclass(frozen=True)
class MutateAction:
    """An ActionType that writes one relation of an entity of its type."""

    name: str
    referent_type: str
    relation: str
    # The values the referent must hold, per relation, to take the action.
    gate: Gate = field(default_factory=dict)
    # A status action writes the status it fixes, so its command names none,
    # and its gate is its source statuses.
    fixes: ValueClass | None = None

    def __post_init__(self) -> None:
        """Hold the gate read-only."""

        freeze_fields(self)

    def takes(self, transition: Transition) -> bool:
        """Whether the action can make this change to the relation it writes."""

        before, after = transition
        admitted = self.gate.get(self.relation)

        return (admitted is None or before in admitted) and (
            self.fixes is None or self.fixes == after
        )


type ActionType = InitAction | MutateAction


@dataclass(frozen=True)
class Actor:
    """A party that initiates events, on stage or off."""

    name: str


@dataclass(frozen=True)
class Persona:
    """One line of a persona file: a speaker's name and its description."""

    name: str
    text: str


# Per speaker id, the personas its file holds.
type PersonasBySpeaker = Mapping[str, tuple[Persona, ...]]


class Draw(Enum):
    """How often a speaker draws a new persona from its pool."""

    PER_SCENARIO = auto()
    PER_SESSION = auto()


@dataclass(frozen=True)
class Speaker:
    """A party that talks, speaking for the actor it represents."""

    id: str
    represents: str
    # Who the speaker is and what it may say, the same for every persona.
    role: str
    # The pool its persona file holds, in the file's order.
    personas: tuple[Persona, ...]
    draw: Draw
    # Whether the speaker asks the other for facts.
    asks: bool


class SourceKind(Enum):
    """Whether a source is a speaker talking or a document quoted."""

    SPEAKER = auto()
    DOCUMENT = auto()


@dataclass(frozen=True)
class Source:
    """Who a disclosure is attributed to: a speaker, or a document."""

    id: str
    # Declared, not derived from the speakers, so a speaker source left
    # without its speaker is caught rather than read as a document.
    kind: SourceKind
    # Read only for ties: a conflict's two sources have equal authority.
    authority: int


def default_source(
    initiator: str,
    named: str | None,
    speakers: Iterable[Speaker],
    sources: Iterable[Source],
) -> str:
    """The source named, else the initiator's speaker, else a document."""

    if named is not None:
        return named

    for speaker in speakers:
        if speaker.represents == initiator:
            return speaker.id

    # Any document will do, the first declared keeps a replay stable.
    for source in sources:
        if source.kind is SourceKind.DOCUMENT:
            return source.id

    # An off-stage actor in a pack with no document is the pack's bug, not a
    # refusal a clause would count.
    raise LookupError(f"no source can state an event of {initiator}")


@dataclass(frozen=True)
class Framing:
    """One way an ActionType occurs: who starts it and who states it."""

    initiator: str
    source: str


@dataclass(frozen=True)
class Linker:
    """Entities of a type that point at another entity by a link."""

    entity_type: str
    link: str


@dataclass(frozen=True)
class RoleFilter:
    """A named condition on which entity of a type a role may bind."""

    name: str
    # None admits an entity of any type.
    entity_type: str | None
    # The values the entity must hold, per relation.
    values: Gate = field(default_factory=dict)
    # Whether the entity's current status must be non-terminal.
    live: bool = False
    # The entity must have no live entity pointing at it in any of these ways.
    no_live_linkers: tuple[Linker, ...] = ()
    # A role the entity must link to the binding of, by any of its links.
    of: str | None = None

    def __post_init__(self) -> None:
        """Hold the required values read-only."""

        freeze_fields(self)


@dataclass(frozen=True)
class LoadedRole:
    """A role of an intent, filled by existing entities of a type."""

    # None for a role an entity of any type may fill.
    entity_type: str | None
    # Whether the role binds every entity its filter passes, not one.
    each: bool = False
    # The name of the role's filter in the pack; None binds any entity of
    # the type.
    filter: str | None = None


class Then(Enum):
    """What becomes of a windowed step still unrun when its window ends."""

    # An obligation: it runs on its own at the window's last session.
    FORCE = auto()
    # An option: the actor didn't follow through, so it is dropped.
    DROP = auto()


@dataclass(frozen=True)
class Window:
    """The sessions after the previous step's that a step may run in."""

    # Both at least 1: a step with no window runs in the previous one's.
    min_sessions: int
    max_sessions: int
    then: Then

    def first_session(self, previous: int) -> int:
        """The window's first session, after the previous step's."""

        return previous + self.min_sessions

    def last_session(self, previous: int) -> int:
        """The window's last session, after the previous step's."""

        return previous + self.max_sessions

    def placed(self, previous: int) -> int:
        """The session scenario generation may have to run the step in."""

        # An obligation unrun by its last session is run there; an option
        # may be taken as early as its first, and dropped after that.
        if self.then is Then.FORCE:
            return self.last_session(previous)

        return self.first_session(previous)


def counts_from(followed: Iterable[int], session: int | None = None) -> int:
    """The session a later step's window and ETA count from."""

    # `followed` holds the sessions of what the step follows: the step
    # groups before it in its instance, or, for a step injected alone, each
    # write on its entity. The latest counts, so each step is spaced from the
    # one just before it. Given the step's own session, only an earlier one
    # counts: a write in that session may come after the step.
    earlier = [
        followed_in
        for followed_in in followed
        if session is None or followed_in < session
    ]
    if not earlier:
        raise ValueError(f"nothing before session {session} to count from")

    return max(earlier)


@dataclass(frozen=True)
class FromValue:
    """An ETA bound: a `DayOffset` of the entity the step acts on or states."""

    relation: str


@dataclass(frozen=True)
class Eta:
    """A step's gap in days from the previous step's session."""

    # None leaves that side of the gap unbounded.
    lo: int | FromValue | None = None
    hi: int | None = None


@dataclass(frozen=True)
class LoadedInitStep:
    """An INIT intent step: its ActionType, the role it makes, its links."""

    action_type: str
    initiator: str
    creates: str
    # Per link of the new entity, the role whose entity it points at.
    links: Mapping[str, str] = field(default_factory=dict)
    # Per link, the filter of the role it points at, which its command
    # names; none for a link opted out or to an unfiltered role.
    filters: Mapping[str, str] = field(default_factory=dict)
    # None states the step by the initiator's default source.
    source: str | None = None
    # None runs the step in the same session as the previous one.
    window: Window | None = None
    eta: Eta | None = None

    def __post_init__(self) -> None:
        """Hold the links and filters read-only."""

        freeze_fields(self)

    @property
    def acts_on(self) -> None:
        """No existing role: the step makes its entity."""

        return None

    @property
    def uses(self) -> tuple[str, ...]:
        """The roles its links point at."""

        return tuple(self.links.values())


@dataclass(frozen=True)
class LoadedMutateStep:
    """A MUTATE or TERMINATE intent step: its ActionType and referent."""

    action_type: str
    initiator: str
    referent: str
    # The source, window and ETA, as on a `LoadedInitStep`.
    source: str | None = None
    window: Window | None = None
    eta: Eta | None = None

    @property
    def acts_on(self) -> str:
        """The role the step acts on: its referent."""

        return self.referent

    @property
    def uses(self) -> tuple[str, ...]:
        """The role the step reads: its referent."""

        return (self.referent,)


type LoadedEventStep = LoadedInitStep | LoadedMutateStep


@dataclass(frozen=True)
class LoadedDisclosureStep:
    """An intent step stating all a role's current values: a READ."""

    role: str
    # Who asks for the READ.
    initiator: str
    source: str
    # None runs the step in the same session as the previous one.
    window: Window | None = None
    eta: Eta | None = None

    @property
    def acts_on(self) -> str:
        """The role the step states."""

        return self.role

    @property
    def uses(self) -> tuple[str, ...]:
        """The role the step reads: the one it states."""

        return (self.role,)


type LoadedStep = LoadedEventStep | LoadedDisclosureStep


@dataclass(frozen=True)
class LoadedAlt:
    """One alternative of a `one_of`: its steps, in order, and its weight."""

    steps: tuple[LoadedStep, ...]
    # At least 1; the draw reads it under every chooser.
    weight: int


@dataclass(frozen=True)
class LoadedOneOf:
    """An intent step running one of its alternatives, drawn by weight."""

    alternatives: tuple[LoadedAlt, ...]
    # The step's own, as on any step; its alternatives' steps carry none.
    window: Window | None = None
    eta: Eta | None = None


type LoadedIntentStep = LoadedStep | LoadedOneOf


def step_groups(starts: Iterable[bool]) -> tuple[tuple[int, ...], ...]:
    """The step numbers landing in each session, given which steps wait."""

    groups: list[list[int]] = []

    # A step waiting for a later session starts a group; any other runs
    # with the step before it.
    for number, start in enumerate(starts):
        if start or not groups:
            groups.append([])
        groups[-1].append(number)

    return tuple(tuple(group) for group in groups)


@dataclass(frozen=True)
class LoadedIntent:
    """A named errand: its roles by name and its steps in order."""

    name: str
    roles: Mapping[str, LoadedRole]
    # A step's number is its place here, a `one_of` one step.
    steps: tuple[LoadedIntentStep, ...]

    def __post_init__(self) -> None:
        """Hold the roles read-only."""

        freeze_fields(self)

    @cached_property
    def step_groups(self) -> tuple[tuple[int, ...], ...]:
        """The step numbers landing in each session the intent runs in."""

        # A windowed step waits for a later session.
        return step_groups(step.window is not None for step in self.steps)

    def first_step(self, group: int) -> int:
        """The number of the group's first step, the one it is known by."""

        return self.step_groups[group][0]

    def group_of(self, step: int) -> int:
        """The place among the step groups of the group holding the step."""

        for group, numbers in enumerate(self.step_groups):
            if step in numbers:
                return group

        raise ValueError(f"{self.name} has no step {step}")

    def forced_tail(self, group: int) -> tuple[int, ...]:
        """The `FORCE` step groups from the group on, up to the first `DROP`."""

        tail: list[int] = []

        # A `DROP` step may never run, so nothing after it is sure to.
        for number in range(group, len(self.step_groups)):
            window = self.steps[self.first_step(number)].window
            # A group after the first starts at a windowed step.
            assert window is not None
            if window.then is not Then.FORCE:
                break
            tail.append(number)

        return tuple(tail)


class Direction(StrEnum):
    """Which way a question's hop walks a link."""

    # From the type declaring the link to the type it points at.
    FORWARD = auto()
    # From the type pointed at back to the type declaring the link.
    BACKWARD = auto()


@dataclass(frozen=True)
class Hop:
    """One structural link a question's path walks, which way, and to what."""

    link: str
    direction: Direction
    # The type of the entity the hop reaches; at the path's last hop, H's.
    end_type: str

    def owner(self, start: NodeId, end: NodeId) -> NodeId:
        """The entity whose INIT wrote the link: the one it leaves."""

        return start if self.direction is Direction.FORWARD else end


@dataclass(frozen=True)
class Wording:
    """The phrases that put the pack's facts into words."""

    # Per ActionType, a verb phrase around the `{referent}` it acted on;
    # the broker's hint only, never a question's.
    verbs: Mapping[str, str]
    # Per (entity type, relation not one of its anchor parts), a noun
    # phrase naming the value of `{holder}`.
    noun_phrases: Mapping[tuple[str, str], str]
    # Per entity type, a template naming an entity by its `{anchor part}`s.
    mentions: Mapping[str, str]
    # Per entity type, how a question's hop names it.
    type_nouns: Mapping[str, str]
    # Per entity type, a passive phrase saying its `{referent}` was created,
    # true of every INIT of the type.
    init_phrases: Mapping[str, str]
    # Per (entity type, status value) a move writes, a passive phrase
    # saying its `{referent}` reached the status, true of every such move.
    status_phrases: Mapping[tuple[str, ValueClass], str]
    # Per structural link, a phrase saying it between two mentions ("is
    # on"); the broker reads it, never a question.
    link_phrases: Mapping[str, str]
    # Per actor, the noun a frame says who acted by ("the bank changed …");
    # the broker reads it, never a question.
    actor_nouns: Mapping[str, str]
    # Per document source, the noun a turn names it by ("the letter
    # says …"); a speaker source is named by its persona, so has none.
    source_nouns: Mapping[str, str]
    # A few exact forms easy to miscopy ("ending 4471", "26.40%"), at least
    # one, for the broker's prompt to show as examples; tied to no class.
    render_examples: tuple[str, ...]
    # Per (link, direction), a phrase for where the core's own hop phrase
    # reads badly.
    hops: Mapping[tuple[str, Direction], str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Hold every phrase table read-only."""

        freeze_fields(self)


@dataclass(frozen=True)
class BindingType:
    """What an injection's shape depends on: the named type, and its hop."""

    named: str
    # None at hops 0, where the named entity holds the pair.
    hop: Hop | None = None

    @property
    def names(self) -> tuple[str, ...]:
        """The named type, then at hops 1 the hop's link, way and holder."""

        hop = self.hop
        if hop is None:
            return (self.named,)

        return (self.named, hop.link, hop.direction.value, hop.end_type)


# A recipe and the binding type it is filled for.
type RecipeBinding = tuple[RecipeName, BindingType]


@dataclass(frozen=True)
class SingleInit:
    """A decoy that is one INIT, as some intent runs it alone."""

    action_type: str


# What a decoy slot may draw: a recipe's decoy form, or a single INIT.
type DecoyEntry = RecipeName | SingleInit


@dataclass(frozen=True)
class LiveCapRange:
    """The fewest and most live entities a type's cap is drawn between."""

    # Both included, and 1 <= lo <= hi.
    lo: int
    hi: int


@dataclass(frozen=True)
class IdleRange:
    """The fewest and most days the pack prefers between two sessions."""

    # Both included, and 1 <= lo <= hi.
    lo: int
    hi: int


# A class the log tells apart by its tag: a value class, or the core's
# conflict, which is no value class but takes a tag from the same names.
type _TaggedClass = type[ValueClass] | type[Contested]

# The core's own value classes, which every loaded pack reads by tag.
_CORE_VALUE_CLASSES: tuple[type[ValueClass], ...] = (DayOffset, CalendarDate)


def shared_class_tags(
    classes: Iterable[type[ValueClass]],
) -> dict[str, tuple[str, ...]]:
    """Per class tag two classes carry, their names, the core's first."""

    # Dicts as ordered sets, so a class many relations use is held once.
    holders: dict[str, dict[_TaggedClass, None]] = {}
    tagged: tuple[_TaggedClass, ...] = (
        *_CORE_VALUE_CLASSES,
        Contested,
        *classes,
    )

    for cls in tagged:
        holders.setdefault(cls.tag, {})[cls] = None

    return {
        tag: tuple(cls.__qualname__ for cls in found)
        for tag, found in sorted(holders.items())
        if len(found) > 1
    }


type _Reads = Mapping[str, frozenset[str]]


@dataclass(frozen=True)
class LoadedPack:
    """What the core reads of a pack: its types, ActionTypes and dialogue."""

    entity_types: Mapping[str, EntityType]
    action_types: Mapping[str, ActionType]
    actors: Mapping[str, Actor]
    speakers: Mapping[str, Speaker]
    # In declaration order, which decides the document a default falls to.
    sources: Mapping[str, Source]
    # The actor whose world this is.
    owner: str
    # The id of the speaker who started the conversation, and why the two
    # are talking; None for a pack built by hand that is never rendered.
    started_by: str | None = None
    occasion: str | None = None
    role_filters: Mapping[str, RoleFilter] = field(default_factory=dict)
    # Per ActionType name, every way the pack has it occur.
    framings: Mapping[str, tuple[Framing, ...]] = field(default_factory=dict)
    # The pack's errands by name, none for a pack built by hand.
    intents: Mapping[str, LoadedIntent] = field(default_factory=dict)
    # Per type with a live cap, the range it is drawn from; a type absent
    # has no cap.
    live_caps: Mapping[str, LiveCapRange] = field(default_factory=dict)
    # None for a pack with no behaviour block, whose logs are not dated.
    idle_range: IdleRange | None = None
    pools: Mapping[str, Pool[Any]] = field(default_factory=dict)
    # First values per (INIT, relation). An INIT's run in this order, so one
    # may read the relations declared before it.
    init_samplers: Mapping[tuple[str, str], Block[Any]] = field(
        default_factory=dict
    )
    # Next values per (entity type, relation).
    step_samplers: Mapping[tuple[str, str], Block[Any]] = field(
        default_factory=dict
    )
    # The (recipe, binding type) pairs whose shape some intent makes, which
    # challenge construction may fill, as the injection-shape check finds
    # them. Empty for a pack built by hand.
    enabled_recipes: frozenset[RecipeBinding] = frozenset()
    # The MUTATE ActionTypes with no step an injected MUTATE may mirror, as
    # the same check finds them, in declaration order: no top-up, lure
    # update or agreeing double disclosure uses them. Empty for a pack built
    # by hand.
    disabled_mutates: tuple[str, ...] = ()
    # Per entry a decoy slot may draw, its weight, derived from the intents
    # and the enabled recipes. Empty for a pack that weights no decoys.
    decoy_mix: Mapping[DecoyEntry, float] = field(default_factory=dict)
    # The phrases questions are written in; None for a pack built by hand
    # that no question is asked of.
    wording: Wording | None = None

    # The tables below are derived from the declarations on construction, so
    # a pack made by `replace` holds its own, never those of its original.

    # Per entity type, the relations some check or derivation reads.
    relations_legality_reads: _Reads = field(
        init=False, repr=False, compare=False
    )
    # Per role filter, then per entity type, the relations the filter reads.
    filter_reads: Mapping[str, _Reads] = field(
        init=False, repr=False, compare=False
    )
    # Per entity type, the relations an INIT's derivations read of it.
    derivation_reads: _Reads = field(init=False, repr=False, compare=False)
    # Per class tag, the value class carrying it: the class of every relation
    # and the core's `DayOffset` and `CalendarDate`. A relation's values are
    # of exactly its class, never a subclass, so a value saved by its tag is
    # read back through its class. A conflict is no value class and has no
    # entry.
    value_classes: Mapping[str, type[ValueClass]] = field(
        init=False, repr=False, compare=False
    )
    # Per ActionType with framings, the initiators the owner does not state.
    contestable_initiators: Mapping[str, frozenset[str]] = field(
        init=False, repr=False, compare=False
    )
    # Per actor, the source of its events when a command names none.
    default_sources: Mapping[str, str] = field(
        init=False, repr=False, compare=False
    )
    # Per (entity type, relation), the MUTATEs writing it, in declaration
    # order. Not per transition: a gate on the relation written decides
    # which MUTATE takes a change, and a status move may have no gate.
    _writers: Mapping[tuple[str, str], tuple[MutateAction, ...]] = field(
        init=False, repr=False, compare=False
    )
    # The owner rule, which framings a conflict may contest.
    _contestable: Callable[[Framing], bool] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Hold every table read-only, refuse bad names, derive the queries."""

        freeze_fields(self)

        # A speaker's disclosures cite its source, so each needs the other.
        speaking = {
            id
            for id, source in self.sources.items()
            if source.kind is SourceKind.SPEAKER
        }
        unmatched = speaking ^ set(self.speakers)
        if unmatched:
            raise ValueError(
                f"speakers and speaker sources differ: {sorted(unmatched)}"
            )

        # A misspelt name would read as an action nobody can contest, and
        # conflicts on it would be refused with no sign of the mistake.
        framings = [
            framing for group in self.framings.values() for framing in group
        ]
        unknown = (
            (self.framings.keys() - self.action_types.keys())
            | ({framing.initiator for framing in framings} - self.actors.keys())
            | ({framing.source for framing in framings} - self.sources.keys())
        )
        if unknown:
            raise ValueError(f"framings name undeclared {sorted(unknown)}")

        # Every later status check reads the status an INIT starts it at.
        unfixed = [
            action.name
            for action in self.action_types.values()
            if isinstance(action, InitAction)
            and not _fixes_entry_status(self.entity_types, action)
        ]
        if unfixed:
            raise ValueError(f"INITs fix no entry status: {sorted(unfixed)}")

        # A value is read back through the one class of its tag.
        shared = shared_class_tags(self._relation_classes())
        if shared:
            raise ValueError(f"classes share a class tag: {shared}")

        self._derive_tables()

    def _relation_classes(self) -> Iterator[type[ValueClass]]:
        """The class of every relation of every type, repeats included."""

        for entity_type in self.entity_types.values():
            yield from entity_type.relations.values()

    def _derive_tables(self) -> None:
        """Compute the tables legality queries, once per pack."""

        filter_reads = {
            name: _filter_reads(role_filter, self.entity_types)
            for name, role_filter in self.role_filters.items()
        }
        derivation_reads = _derivation_reads(
            self.entity_types, self.action_types
        )
        legality_reads = _legality_reads(
            self.entity_types,
            self.action_types,
            derivation_reads,
            filter_reads.values(),
        )
        rule = owner_rule(self.speakers.values(), self.owner)
        contestable = _contestable_initiators(self.framings, rule)
        defaults = _default_sources(self.actors, self.speakers, self.sources)
        value_classes: list[type[ValueClass]] = [
            *self._relation_classes(),
            *_CORE_VALUE_CLASSES,
        ]
        by_tag = {cls.tag: cls for cls in value_classes}

        set_table = object.__setattr__
        set_table(self, "filter_reads", freeze_nested(filter_reads))
        set_table(self, "derivation_reads", freeze_nested(derivation_reads))
        set_table(
            self, "relations_legality_reads", freeze_nested(legality_reads)
        )
        set_table(self, "contestable_initiators", freeze_nested(contestable))
        set_table(self, "default_sources", freeze_nested(defaults))
        set_table(self, "value_classes", freeze(by_tag))
        set_table(self, "_writers", freeze_nested(_writers(self.action_types)))
        set_table(self, "_contestable", rule)

    def action_for(
        self, entity_type: str, relation: str, transition: Transition
    ) -> MutateAction | None:
        """The ActionType that makes this write on this type, if one does."""

        candidates = self._writers.get((entity_type, relation), ())

        return next(
            (action for action in candidates if action.takes(transition)),
            None,
        )

    def writers(
        self, entity_type: str, relation: str, *, injectable: bool = False
    ) -> tuple[MutateAction, ...]:
        """The MUTATEs writing the pair, in declaration order."""

        # Injectable, only those an injected MUTATE may mirror: the ones the
        # shape check leaves.
        writers = self._writers.get((entity_type, relation), ())
        if not injectable:
            return writers

        return tuple(
            action
            for action in writers
            if action.name not in self.disabled_mutates
        )

    def framing(self, step: LoadedMutateStep) -> Framing:
        """The step's framing: its initiator, and the source stating it."""

        source = step.source or self.default_sources[step.initiator]

        return Framing(step.initiator, source)

    def contestable(self, framing: Framing) -> bool:
        """Whether a conflict may contest the framing, by the owner rule."""

        return self._contestable(framing)

    def passes_owner_rule(self, action: str) -> bool:
        """Whether someone other than the owner's speaker states the action."""

        return bool(self.contestable_initiators.get(action, frozenset()))

    def shared_initiators(self, first: str, second: str) -> frozenset[str]:
        """The initiators both actions have a contestable framing for."""

        initiators = self.contestable_initiators

        return initiators.get(first, frozenset()) & initiators.get(
            second, frozenset()
        )


def _fixes_entry_status(
    entity_types: Mapping[str, EntityType], action: InitAction
) -> bool:
    """Whether the INIT fixes its type's status, if the type has one."""

    entity_type = entity_types.get(action.referent_type)

    return (
        entity_type is None
        or entity_type.status is None
        or entity_type.status in action.fixes
    )


def _status_relations(
    entity_types: Mapping[str, EntityType], entity_type: str
) -> set[str]:
    """The type's status relation, none for a type without one."""

    status = entity_types[entity_type].status

    return set() if status is None else {status}


def _gated_relations(
    entity_types: Mapping[str, EntityType],
    action_types: Mapping[str, ActionType],
    entity_type: str,
) -> set[str]:
    """The relations of the type that an action or endpoint gate reads."""

    gated: set[str] = set()

    for action in action_types.values():
        if isinstance(action, MutateAction):
            if action.referent_type == entity_type:
                gated.update(action.gate)
            continue

        targets = entity_types[action.referent_type].links
        for link, gate in action.links.items():
            if entity_type in targets[link]:
                gated.update(gate)

    return gated


def _filter_reads(
    role_filter: RoleFilter, entity_types: Mapping[str, EntityType]
) -> _Reads:
    """The relations, per entity type, that the role filter reads."""

    # A filter of any type reads its relations wherever a type has them.
    types = (
        entity_types
        if role_filter.entity_type is None
        else (role_filter.entity_type,)
    )
    reads: dict[str, set[str]] = {}

    for entity_type in types:
        read = set(role_filter.values) & set(
            entity_types[entity_type].relations
        )
        if role_filter.live:
            read |= _status_relations(entity_types, entity_type)
        reads[entity_type] = read

    # A link is never contested, so `of` reads no relation.
    for linker in role_filter.no_live_linkers:
        reads.setdefault(linker.entity_type, set()).update(
            {linker.link} | _status_relations(entity_types, linker.entity_type)
        )

    # Read-only itself, as the pack's table holds it under the filter's name.
    return freeze(
        {
            entity_type: frozenset(relations)
            for entity_type, relations in reads.items()
        }
    )


def _derivation_reads(
    entity_types: Mapping[str, EntityType],
    action_types: Mapping[str, ActionType],
) -> _Reads:
    """The relations, per entity type, that an INIT's `Copy` reads of it."""

    reads: dict[str, set[str]] = {name: set() for name in entity_types}

    # A `ByType` reads only the type, a `CopyLink` only a link, so neither
    # reads a relation. A `via` naming no link is the predicate's to report.
    for action in action_types.values():
        if not isinstance(action, InitAction):
            continue
        links = entity_types[action.referent_type].links
        for derivation in action.derives.values():
            if not isinstance(derivation, Copy):
                continue
            for target in links.get(derivation.via, ()):
                reads.setdefault(target, set()).add(derivation.relation)

    return {
        entity_type: frozenset(relations)
        for entity_type, relations in reads.items()
    }


def _legality_reads(
    entity_types: Mapping[str, EntityType],
    action_types: Mapping[str, ActionType],
    derivation_reads: _Reads,
    filter_reads: Iterable[_Reads],
) -> _Reads:
    """The relations, per entity type, that some check or derivation reads."""

    # Mirrors every read site of legality, so a new kind of read there must
    # be added here: referent and writer gates (`passes` in
    # `legality/_clauses.py`), INIT endpoint gates, role filters
    # (`role_filters.judge`), liveness, and derivations (`_derive` in
    # `legality/_init.py`).
    filter_reads = tuple(filter_reads)

    return {
        entity_type: frozenset(
            _status_relations(entity_types, entity_type).union(
                _gated_relations(entity_types, action_types, entity_type),
                derivation_reads.get(entity_type, frozenset()),
                *(
                    reads.get(entity_type, frozenset())
                    for reads in filter_reads
                ),
            )
        )
        for entity_type in entity_types
    }


def owners_speakers(speakers: Iterable[Speaker], owner: str) -> set[str]:
    """The ids of the speakers who talk for the owner."""

    return {speaker.id for speaker in speakers if speaker.represents == owner}


def owner_rule(
    speakers: Iterable[Speaker], owner: str
) -> Callable[[Framing], bool]:
    """The test of a framing a conflict may contest: the owner rule."""

    # The owner can't be unsure of a change it stated itself.
    owners = owners_speakers(speakers, owner)

    def contestable(framing: Framing) -> bool:
        """Whether someone other than the owner's speaker states it."""

        return framing.source not in owners

    return contestable


def equally_weighty(sources: Iterable[Source]) -> tuple[tuple[str, str], ...]:
    """Every ordered pair of sources a conflict may cite, in a fixed order."""

    # One document may state both values, as two messages; one speaker
    # giving two figures reads as a self-correction.
    sources = tuple(sources)

    return tuple(
        (first.id, second.id)
        for first in sources
        for second in sources
        if first.authority == second.authority
        and not (first.id == second.id and first.kind is SourceKind.SPEAKER)
    )


def _contestable_initiators(
    framings: Mapping[str, tuple[Framing, ...]],
    contestable: Callable[[Framing], bool],
) -> Mapping[str, frozenset[str]]:
    """Per action, the initiators of its framings the owner does not state."""

    return {
        action: frozenset(
            framing.initiator for framing in group if contestable(framing)
        )
        for action, group in framings.items()
    }


def _default_sources(
    actors: Mapping[str, Actor],
    speakers: Mapping[str, Speaker],
    sources: Mapping[str, Source],
) -> Mapping[str, str]:
    """Per actor, its default source, refusing an actor that has none."""

    defaults: dict[str, str] = {}
    sourceless: list[str] = []

    for actor in actors:
        try:
            defaults[actor] = default_source(
                actor, None, speakers.values(), sources.values()
            )
        except LookupError:
            sourceless.append(actor)

    # Caught here, the pack's bug never waits for a command to run.
    if sourceless:
        raise ValueError(
            f"actors with no speaker and no document: {sorted(sourceless)}"
        )

    return defaults


def _writers(
    action_types: Mapping[str, ActionType],
) -> Mapping[tuple[str, str], tuple[MutateAction, ...]]:
    """Per (entity type, relation), the MUTATEs writing it, in order."""

    writers: dict[tuple[str, str], list[MutateAction]] = {}

    for action in action_types.values():
        if isinstance(action, MutateAction):
            key = (action.referent_type, action.relation)
            writers.setdefault(key, []).append(action)

    return {key: tuple(actions) for key, actions in writers.items()}
