import warnings
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Set
from dataclasses import dataclass
from enum import Enum
from itertools import chain, product
from string import Formatter
from typing import Any, Self, assert_never

from mbench.core.dates import DateConstraint, feasible
from mbench.core.records.frozen import freeze_fields
from mbench.core.records.log import CONTEST, READ
from mbench.core.values import samplers
from mbench.core.values.day_offset import DayOffset
from mbench.core.values.protocol import ValueClass
from mbench.core.values.rendering import can_say, needs_writing_date, say
from mbench.core.values.samplers import Block
from mbench.packs.declared import (
    ANY,
    Created,
    Dialogue,
    DisclosureStep,
    Each,
    EventStep,
    Existing,
    Init,
    Intent,
    IntentStep,
    OneOf,
    Pack,
    Sampled,
    Step,
    TypeBlock,
    Values,
    Where,
    Wording,
)
from mbench.packs.personas import MalformedPersonaFile, Persona, read_personas
from mbench.packs.sampler_trees import (
    Copied,
    Given,
    Open,
    draws_from_a_range,
    inline_options,
    leaves,
    needs_current,
    pools,
    reads,
    starts,
)
from mbench.packs.spec import (
    ActionType,
    ByType,
    Copy,
    CopyLink,
    Framing,
    FromValue,
    Gate,
    InitAction,
    MutateAction,
    SourceKind,
    Speaker,
    Then,
    default_source,
    owners_speakers,
)

# Per type, the ActionTypes the loader derives from its block.
type ActionsByType = Mapping[str, tuple[ActionType, ...]]
# Per speaker id, the personas its file holds.
type PersonasBySpeaker = Mapping[str, tuple[Persona, ...]]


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
    DISTINCT_ACTION_TYPE_NAMES = (
        "ActionType names are distinct and none is the core's `READ` or"
        " `CONTEST`, so a name finds one ActionType and the core's action"
        " types stay the core's"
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
    PERSONA_NAMED_LIKE_A_VALUE = (
        "no persona is named, case aside, as any value of a pool or an inline"
        " `Choice` list is said, so a greeting can't read as a fact"
    )
    WORDING_COMPLETE = (
        "every ActionType has a verb with a `{referent}` slot, every askable"
        " relation a noun phrase, every relation of a pack class a render"
        " hint, every type a noun and a mention template whose slots are"
        " exactly its anchor parts, and every actor a noun, so every fact can"
        " be put into words"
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
    STEP_FITS_ACTION_TYPE = (
        "every event step fits its ActionType: an INIT step `creates` and a"
        " MUTATE step acts on a `referent`, never both; the referent is a role"
        " of the ActionType's type, which a role open to `ANY` has only if its"
        " filter fixes it; and each link the step names, on an INIT only, is"
        " one its type declares, to a role of a type the link may point at"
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
    # A warning, not an error: a pack may leave a type out of the world on
    # purpose.
    INIT_ON_EVERY_TYPE = (
        "every type has an INIT; one with none never exists in an empty world"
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
        super().__init__("pack fails its load checks:\n" + "\n".join(lines))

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


@dataclass(frozen=True)
class _ResolvedPack:
    """A pack past name resolution, with the lookups its checks share.

    Its names are resolved, so a type, INIT or relation the pack names is
    declared, once: the checks index `blocks` and `inits` without guards.
    Its persona files are parsed, so `personas` holds each speaker's
    personas by speaker id.
    """

    pack: Pack
    actions: ActionsByType
    personas: PersonasBySpeaker
    blocks: Mapping[str, TypeBlock]
    # Every ActionType by name, and the INITs among them.
    action_types: Mapping[str, ActionType]
    inits: Mapping[str, InitAction]

    def __post_init__(self) -> None:
        """Hold the ActionTypes, personas and lookups read-only."""

        freeze_fields(self)

    @classmethod
    def of(
        cls,
        pack: Pack,
        actions: ActionsByType,
        personas: PersonasBySpeaker,
    ) -> Self:
        """The pack, its ActionTypes and personas, and lookups over them."""

        action_types = {
            action.name: action
            for typed in actions.values()
            for action in typed
        }

        return cls(
            pack=pack,
            actions=actions,
            personas=personas,
            blocks={block.name: block for block in pack.types},
            action_types=action_types,
            inits={init.name: init for init in _inits(action_types.values())},
        )


def check_pack(
    pack: Pack, derive: Callable[[TypeBlock], Iterable[ActionType]]
) -> ActionsByType:
    """Refuse a pack breaking a rule, warn of the rest, return ActionTypes."""

    # The checks and the derivation read resolved names, so a dangling one,
    # a type name given twice, or a persona file the pack lacks, stops the
    # load first.
    personas = _resolve_names(pack)
    # Derived once, so the checks and the loaded pack read the same writes.
    actions = {block.name: tuple(derive(block)) for block in pack.types}
    resolved = _ResolvedPack.of(pack, actions, personas)
    _run_checks(resolved)
    _run_warnings(resolved)

    return actions


def _resolve_names(pack: Pack) -> dict[str, tuple[Persona, ...]]:
    """Refuse a pack naming anything it lacks or twice; return its personas."""

    personas, persona_failures = _read_personas(pack)
    _refuse(
        chain(
            _type_name_failures(pack),
            _intent_name_failures(pack),
            _role_declaration_failures(pack),
            _step_action_type_failures(pack),
            _undeclared_names(pack),
            persona_failures,
        )
    )

    return personas


def _run_checks(resolved: _ResolvedPack) -> None:
    """Refuse a pack, its names resolved, that breaks a structural rule."""

    _refuse(
        chain(
            _recipe_failures(resolved),
            _anchor_writer_failures(resolved),
            _derived_writer_failures(resolved),
            _day_offset_writer_failures(resolved),
            _action_name_failures(resolved),
            _sampler_read_failures(resolved),
            _pool_failures(resolved),
            _branch_failures(resolved),
            _step_only_failures(resolved),
            _first_value_failures(resolved),
            _persona_name_failures(resolved),
            _wording_failures(resolved),
            _anchorless_failures(resolved),
            _window_failures(resolved),
            _one_of_failures(resolved),
            _created_before_use_failures(resolved),
            _eta_read_failures(resolved),
            _date_failures(resolved),
            _each_type_failures(resolved),
            _endpoint_filter_failures(resolved),
            _step_fit_failures(resolved),
            _double_write_failures(resolved),
            _live_cap_failures(resolved),
            _unused_action_type_failures(resolved),
            _grid_cell_failures(resolved),
            _dead_one_of_failures(resolved),
        )
    )


def _run_warnings(resolved: _ResolvedPack) -> None:
    """Warn of each way a pack that passed its checks differs from the usual."""

    found = chain(
        (
            Failure(Check.INIT_ON_EVERY_TYPE, (block.name,))
            for block in resolved.pack.types
            if not block.inits
        ),
        _stuck_status_failures(resolved),
    )

    for failure in found:
        # Past this function, `check_pack` and the loader, so the warning
        # points at the line loading the pack.
        warnings.warn(PackLoadWarning(failure), stacklevel=4)


def _refuse(failures: Iterable[Failure]) -> None:
    """Raise every failure found at once, if there is any."""

    found = list(failures)
    if found:
        raise PackLoadError(found)


def _type_name_failures(pack: Pack) -> Iterator[Failure]:
    """Each type name given to more than one block, once each."""

    counts = Counter(block.name for block in pack.types)

    for name in sorted(name for name, count in counts.items() if count > 1):
        yield Failure(Check.DISTINCT_TYPE_NAMES, (name,))


def _intent_name_failures(pack: Pack) -> Iterator[Failure]:
    """Each intent name given to more than one intent, once each."""

    counts = Counter(intent.name for intent in pack.intents)

    for name in sorted(name for name, count in counts.items() if count > 1):
        yield Failure(Check.DISTINCT_INTENT_NAMES, (name,))


def _role_declaration_failures(pack: Pack) -> Iterator[Failure]:
    """Each role an intent both declares and creates, or creates twice."""

    for intent in pack.intents:
        # A `Created` entry filters a created role, declaring nothing more.
        declared = (
            name
            for name, role in intent.roles.items()
            if not isinstance(role, Created)
        )
        counts = Counter(chain(declared, intent.created()))
        for role in sorted(role for role, count in counts.items() if count > 1):
            yield Failure(Check.ONE_DECLARATION_PER_ROLE, (intent.name, role))


def _step_action_type_failures(pack: Pack) -> Iterator[Failure]:
    """Each event step naming an ActionType no type block declares."""

    declared = _declared_action_types(pack)

    for intent in pack.intents:
        for where, step in _placed_steps(intent):
            if isinstance(step, EventStep) and step.action_type not in declared:
                yield Failure(
                    Check.STEP_ACTION_TYPE_DECLARED,
                    (*where, step.action_type),
                )


def _declared_action_types(pack: Pack) -> set[str]:
    """The ActionType names the pack's type blocks give."""

    return {name for block in pack.types for name in block.action_type_names()}


def _undeclared_names(pack: Pack) -> Iterator[Failure]:
    """Each name the pack uses but never declares."""

    blocks = {block.name: block for block in pack.types}

    for block in pack.types:
        yield from _block_failures(block, blocks)
    yield from _sampler_key_failures(pack.values, blocks)
    yield from _dialogue_failures(pack.dialogue)
    yield from _wording_key_failures(pack, blocks)

    declared = _IntentNames(
        links={link for block in pack.types for link in block.links},
        actors={actor.name for actor in pack.dialogue.actors},
        sources={source.id for source in pack.dialogue.sources},
    )
    for intent in pack.intents:
        yield from _intent_failures(intent, blocks, declared)

    for entity_type in pack.live_caps:
        if entity_type not in blocks:
            yield _undeclared("live caps", entity_type)


def _undeclared(*names: str) -> Failure:
    """A dangling name, after the names that locate it."""

    return Failure(Check.UNDECLARED_NAME, names)


def _block_failures(
    block: TypeBlock, blocks: Mapping[str, TypeBlock]
) -> Iterator[Failure]:
    """The undeclared names in a block's status, anchor, gates, links, INITs."""

    if block.status is not None and block.status not in block.relations:
        yield _undeclared(block.name, block.status)
    # Refused here so the load names it; `EntityType` would refuse it later
    # with a bare `ValueError`, its guard for packs built by hand.
    for part in block.anchor:
        if part not in block.relations:
            yield _undeclared(block.name, part)

    # A gate on a relation the type lacks could never be met.
    for relation, rel in block.relations.items():
        for gated in sorted(rel.gate.keys() - block.relations.keys()):
            yield _undeclared(block.name, rel.extended_by or relation, gated)
    for move in block.status_moves:
        for gated in sorted(move.gate.keys() - block.relations.keys()):
            yield _undeclared(block.name, move.name, gated)

    for link, targets in block.links.items():
        for target in sorted(targets - blocks.keys()):
            yield _undeclared(block.name, link, target)

    for init in block.inits:
        yield from _init_failures(init, block, blocks)


def _init_failures(
    init: Init, block: TypeBlock, blocks: Mapping[str, TypeBlock]
) -> Iterator[Failure]:
    """The undeclared links, relations and types an INIT names."""

    for link, gate in init.links.items():
        if link not in block.links:
            yield _undeclared(init.name, link)
            continue

        # The endpoint's gate reads the type the link reaches.
        for target in sorted(block.links[link] & blocks.keys()):
            relations = blocks[target].relations
            for gated in sorted(gate.keys() - relations.keys()):
                yield _undeclared(init.name, link, target, gated)

    for name, provenance in init.provenance.items():
        # A copied link sets a link of the type, every other a relation.
        declared = (
            block.links if isinstance(provenance, CopyLink) else block.relations
        )
        if name not in declared:
            yield _undeclared(init.name, name)

        match provenance:
            case Copy(via, relation):
                yield from _reached_failures(
                    init, block, blocks, via, relation, copies_link=False
                )
            case CopyLink(via, link):
                yield from _reached_failures(
                    init, block, blocks, via, link, copies_link=True
                )
            case ByType(via, values):
                if via not in block.links:
                    yield _undeclared(init.name, via)
                for entity_type in sorted(values.keys() - blocks.keys()):
                    yield _undeclared(init.name, via, entity_type)


def _reached_failures(
    init: Init,
    block: TypeBlock,
    blocks: Mapping[str, TypeBlock],
    via: str,
    name: str,
    copies_link: bool,
) -> Iterator[Failure]:
    """A copy's undeclared link, or a type it reaches lacking what it copies."""

    if via not in block.links:
        yield _undeclared(init.name, via)
        return

    # An undeclared target is already reported with the link's own names.
    for target in sorted(block.links[via] & blocks.keys()):
        reached = blocks[target]
        declared = reached.links if copies_link else reached.relations
        if name not in declared:
            yield _undeclared(init.name, via, target, name)


@dataclass(frozen=True)
class _IntentNames:
    """The names, beside types and roles, a pack declares for intents."""

    links: Set[str]
    actors: Set[str]
    sources: Set[str]


def _intent_failures(
    intent: Intent, blocks: Mapping[str, TypeBlock], declared: _IntentNames
) -> Iterator[Failure]:
    """The undeclared types, links, roles, actors and sources of an intent."""

    created = set(intent.created())
    role_blocks = _role_blocks(intent, blocks)

    # An `of` reads a binding made before its own role's.
    earlier: set[str] = set()
    for name, role in intent.roles.items():
        if isinstance(role, Created):
            if name not in created:
                yield _undeclared(intent.name, name)
        elif role.entity_type is not ANY and role.entity_type not in blocks:
            yield _undeclared(intent.name, name, role.entity_type)

        if role.where is not None:
            failures = _filter_failures(
                role.where,
                role_blocks.get(name, ()),
                blocks,
                frozenset(earlier),
            )
            for names in failures:
                yield _undeclared(intent.name, name, *names)
        earlier.add(name)

    roles = intent.roles.keys() | created

    # A name several steps use dangles once, where it first appears.
    dangling = dict.fromkeys(
        name
        for step in intent.every_step()
        for name in chain(
            _missing(_step_roles(step), roles),
            _missing(_step_links(step), declared.links),
            _missing((step.initiator,), declared.actors),
            _missing(
                () if step.source is None else (step.source,), declared.sources
            ),
            _unread_relations(step, role_blocks),
        )
    )
    for name in dangling:
        yield _undeclared(intent.name, name)


def _filter_failures(
    where: Where,
    candidates: tuple[TypeBlock, ...],
    blocks: Mapping[str, TypeBlock],
    earlier: Set[str],
) -> Iterator[tuple[str, ...]]:
    """The undeclared names in a role's filter, each after what locates it."""

    # A role of any type may bind an entity of every type, so a relation or
    # value dangles only if no type could hold it. A role of an undeclared
    # type is already reported, and nothing is known of its relations; nor
    # of a created role's whose step is no INIT, which the step checks own.
    if candidates:
        yield from _value_failures(where.values, candidates)

    for linker in where.no_live_linkers:
        if linker.entity_type not in blocks:
            yield (linker.entity_type,)
        elif linker.link not in blocks[linker.entity_type].links:
            yield linker.entity_type, linker.link

    if where.of is not None and where.of not in earlier:
        yield (where.of,)


def _value_failures(
    values: Gate, candidates: Iterable[TypeBlock]
) -> Iterator[tuple[str, ...]]:
    """Each relation no candidate type has, and each value none can hold."""

    candidates = tuple(candidates)

    for relation, admitted in values.items():
        classes = tuple(
            block.relations[relation].cls
            for block in candidates
            if relation in block.relations
        )
        if not classes:
            yield (relation,)
            continue

        for value in sorted(admitted, key=repr):
            if not isinstance(value, classes):
                yield relation, repr(value)


def _step_roles(step: Step) -> Iterator[str]:
    """The roles a step uses, but not the one it creates."""

    if isinstance(step, DisclosureStep):
        yield step.role
        return

    if step.referent is not None:
        yield step.referent
    yield from step.linked_roles.values()


def _role_blocks(
    intent: Intent, blocks: Mapping[str, TypeBlock]
) -> dict[str, tuple[TypeBlock, ...]]:
    """Per role of a declared type, the type blocks its entity may be of."""

    found: dict[str, tuple[TypeBlock, ...]] = {}

    for name, role in intent.roles.items():
        if isinstance(role, Created):
            continue
        if role.entity_type is ANY:
            found[name] = tuple(blocks.values())
        elif role.entity_type in blocks:
            found[name] = (blocks[role.entity_type],)

    # A created role is of the type the first INIT creating it makes, once
    # that INIT resolves; a role also declared keeps its declared type.
    makers = {
        init.name: block for block in blocks.values() for init in block.inits
    }
    for step in intent.every_step():
        if (
            isinstance(step, EventStep)
            and step.creates is not None
            and step.action_type in makers
        ):
            found.setdefault(step.creates, (makers[step.action_type],))

    return found


def _referent(step: IntentStep) -> str | None:
    """The role whose entity the step acts on or states, none for an INIT."""

    match step:
        case DisclosureStep():
            return step.role
        case EventStep():
            return step.referent
        # Its alternatives may act on different roles.
        case OneOf():
            return None


def _read_relation(step: IntentStep) -> str | None:
    """The relation the step's ETA reads its lower bound from, if it does."""

    if step.eta is None:
        return None

    lo, _ = step.eta

    return lo.relation if isinstance(lo, FromValue) else None


def _unread_relations(
    step: Step, role_blocks: Mapping[str, tuple[TypeBlock, ...]]
) -> Iterator[str]:
    """The relation an ETA reads, if no type its referent may be has it."""

    relation, referent = _read_relation(step), _referent(step)

    # A step with no referent, or a referent of an unknown type, is reported
    # by the ETA read check or by its own dangling name.
    if relation is None or referent is None or referent not in role_blocks:
        return

    if not any(relation in block.relations for block in role_blocks[referent]):
        yield relation


def _step_links(step: Step) -> Iterable[str]:
    """The links a step names, none for a READ."""

    return () if isinstance(step, DisclosureStep) else step.links


def _missing(names: Iterable[str], declared: Set[str]) -> Iterator[str]:
    """The names, in order, that are not among those declared."""

    return (name for name in names if name not in declared)


def _window_failures(resolved: _ResolvedPack) -> Iterator[Failure]:
    """Each step whose window is malformed, or sits inside an alternative."""

    for intent in resolved.pack.intents:
        for number, step in enumerate(intent.steps):
            where = (intent.name, f"step {number}")
            if not _window_well_formed(step, first=number == 0):
                yield Failure(Check.WINDOW_WELL_FORMED, where)

            for place, inner in _alternative_steps(step):
                if not _unwindowed(inner):
                    yield Failure(Check.WINDOW_WELL_FORMED, (*where, *place))


def _alternative_steps(
    step: IntentStep,
) -> Iterator[tuple[tuple[str, str], Step]]:
    """Each step inside the `one_of`'s alternatives, after where it sits."""

    if not isinstance(step, OneOf):
        return

    for index, alternative in enumerate(step.alternatives):
        for number, inner in enumerate(alternative.steps):
            yield (f"alternative {index}", f"step {number}"), inner


def _unwindowed(step: IntentStep) -> bool:
    """Whether the step has no window, no `then` and no bounded ETA."""

    # An ETA with no bound is no ETA, so it needs no window.
    return (
        step.after is None
        and step.then is None
        and step.eta in (None, (None, None))
    )


def _window_well_formed(step: IntentStep, first: bool) -> bool:
    """Whether the step's window, ETA and `then` fit together and its place."""

    if step.after is None:
        return _unwindowed(step)

    fewest, most = step.after

    return step.then is not None and not first and 1 <= fewest <= most


def _one_of_failures(resolved: _ResolvedPack) -> Iterator[Failure]:
    """Each `one_of` with no alternative, and each empty or unweighted one."""

    for intent in resolved.pack.intents:
        for number, step in enumerate(intent.steps):
            if not isinstance(step, OneOf):
                continue

            where = (intent.name, f"step {number}")
            if not step.alternatives:
                yield Failure(Check.ONE_OF_WELL_FORMED, where)

            for index, alternative in enumerate(step.alternatives):
                if not alternative.steps or alternative.weight < 1:
                    yield Failure(
                        Check.ONE_OF_WELL_FORMED,
                        (*where, f"alternative {index}"),
                    )


def _created_before_use_failures(resolved: _ResolvedPack) -> Iterator[Failure]:
    """Each use of a created role that no earlier step may have created."""

    for intent in resolved.pack.intents:
        created = set(intent.created())
        # The created roles that may hold an entity by the current step.
        made: set[str] = set()

        for number, step in enumerate(intent.steps):
            where = (intent.name, f"step {number}")
            if not isinstance(step, OneOf):
                yield from _unmade_uses(where, step, created, made)
                continue

            # Only one alternative runs, so each starts from what came
            # before, and a later step may use what any of them made.
            made_by_any: set[str] = set()
            for index, alternative in enumerate(step.alternatives):
                inside = set(made)
                for inner_number, inner in enumerate(alternative.steps):
                    place = (
                        *where,
                        f"alternative {index}",
                        f"step {inner_number}",
                    )
                    yield from _unmade_uses(place, inner, created, inside)
                made_by_any |= inside
            made |= made_by_any


def _unmade_uses(
    where: tuple[str, ...], step: Step, created: Set[str], made: set[str]
) -> Iterator[Failure]:
    """Each created role the step uses before it is made; adds what it makes."""

    for role in dict.fromkeys(_step_roles(step)):
        if role in created and role not in made:
            yield Failure(Check.CREATED_BEFORE_USE, (*where, role))

    if isinstance(step, EventStep) and step.creates is not None:
        made.add(step.creates)


def _eta_read_failures(resolved: _ResolvedPack) -> Iterator[Failure]:
    """Each ETA reading a relation not a `DayOffset`, or with no referent."""

    blocks = resolved.blocks

    for intent in resolved.pack.intents:
        role_blocks = _role_blocks(intent, blocks)
        for number, step in enumerate(intent.steps):
            relation, referent = _read_relation(step), _referent(step)
            if relation is None:
                continue

            if referent is None:
                yield Failure(
                    Check.ETA_READS_A_DAY_OFFSET,
                    (intent.name, f"step {number}", relation),
                )
                continue

            # A role of any type reads the relation wherever a type has it.
            # A created role whose step is no INIT has no type here, which
            # the step fit check reports.
            classes = (
                block.relations[relation].cls
                for block in role_blocks.get(referent, ())
                if relation in block.relations
            )
            if not all(issubclass(cls, DayOffset) for cls in classes):
                yield Failure(
                    Check.ETA_READS_A_DAY_OFFSET,
                    (intent.name, f"step {number}", relation),
                )


def _date_failures(resolved: _ResolvedPack) -> Iterator[Failure]:
    """Each windowed step whose ETA its own window can't meet."""

    for intent in resolved.pack.intents:
        for number, step in enumerate(intent.steps):
            # A malformed window places the step nowhere; the window check
            # reports it.
            if not _window_well_formed(step, first=number == 0):
                continue

            if not _eta_fits_window(step):
                yield Failure(
                    Check.DATES_CAN_BE_MET, (intent.name, f"step {number}")
                )


def _eta_fits_window(step: IntentStep) -> bool:
    """Whether the step's ETA can be met where its window places it."""

    if step.after is None or step.eta is None:
        return True

    # An ETA ties a step only to the step before it, and the sessions
    # between two steps only to each other, so an intent's dates can be met
    # iff each step's can, judged alone from the session before it.
    fewest, most = step.after
    sessions_after = most if step.then is Then.FORCE else fewest
    placed = sessions_after + 1
    lo, hi = step.eta
    chain = (
        DateConstraint(session, session + 1, lower=1)
        for session in range(1, placed)
    )
    # A missing or `from_value` lower bound adds none; the chain already
    # keeps the sessions in order.
    eta = DateConstraint(
        1, placed, lower=lo if isinstance(lo, int) else 0, upper=hi
    )

    return feasible(placed, (*chain, eta))


def _each_type_failures(resolved: _ResolvedPack) -> Iterator[Failure]:
    """Each `Each` role left open to any type."""

    for intent in resolved.pack.intents:
        for name, role in intent.roles.items():
            if isinstance(role, Each) and role.entity_type is ANY:
                yield Failure(Check.EACH_ROLE_HAS_A_TYPE, (intent.name, name))


def _endpoint_filter_failures(resolved: _ResolvedPack) -> Iterator[Failure]:
    """Each checked link of an INIT step whose role's filter can't be named."""

    for intent in resolved.pack.intents:
        for where, step in _placed_steps(intent):
            if (
                not isinstance(step, EventStep)
                or step.action_type not in resolved.inits
            ):
                continue

            for link, role_name in step.checked_links.items():
                role = intent.roles.get(role_name)
                if role is None:
                    continue
                # One command per entity names no binding to judge `of` by.
                if isinstance(role, Each) or (
                    role.where is not None and role.where.of is not None
                ):
                    yield Failure(
                        Check.ENDPOINT_FILTER_NAMEABLE, (*where, link)
                    )


def _step_fit_failures(resolved: _ResolvedPack) -> Iterator[Failure]:
    """Each event step whose shape, referent or links don't fit its type."""

    for intent in resolved.pack.intents:
        role_types = _role_types(intent, resolved.blocks)
        for where, step in _placed_steps(intent):
            if isinstance(step, EventStep):
                action = resolved.action_types[step.action_type]
                yield from _unfit(where, step, action, role_types, resolved)


def _unfit(
    where: tuple[str, ...],
    step: EventStep,
    action: ActionType,
    role_types: Mapping[str, frozenset[str]],
    resolved: _ResolvedPack,
) -> Iterator[Failure]:
    """The ways the step doesn't fit its ActionType, one failure each."""

    is_init = isinstance(action, InitAction)
    # The shape alone, as a step of the wrong shape has no referent or new
    # entity to judge.
    shape = (step.creates is not None, step.referent is not None)
    if shape != (is_init, not is_init):
        yield Failure(Check.STEP_FITS_ACTION_TYPE, (*where, step.action_type))
        return

    # A role of unknown type, created by a step of the wrong shape, is
    # reported at that step.
    if step.referent is not None and role_types.get(
        step.referent, frozenset({action.referent_type})
    ) != {action.referent_type}:
        yield Failure(Check.STEP_FITS_ACTION_TYPE, (*where, step.referent))

    # Links are the new entity's, so a MUTATE step has none to name.
    links = resolved.blocks[action.referent_type].links if is_init else {}
    for link, role in step.linked_roles.items():
        # A role of unknown type is reported where it is created.
        types = role_types.get(role, frozenset())
        if link not in links or not types <= links[link]:
            yield Failure(Check.STEP_FITS_ACTION_TYPE, (*where, link))


def _role_types(
    intent: Intent, blocks: Mapping[str, TypeBlock]
) -> dict[str, frozenset[str]]:
    """Per role of a known type, the types its entity may be of."""

    found: dict[str, frozenset[str]] = {}

    for name, candidates in _role_blocks(intent, blocks).items():
        role = intent.roles.get(name)
        # An `Each` role left open is the `Each` type check's to report.
        if isinstance(role, Each) and role.entity_type is ANY:
            continue
        # An `Existing` one is of every type its filter's values let it be.
        if isinstance(role, Existing) and role.entity_type is ANY:
            values = {} if role.where is None else role.where.values
            candidates = tuple(
                block
                for block in candidates
                if not any(_value_failures(values, (block,)))
            )
        found[name] = frozenset(block.name for block in candidates)

    return found


def _double_write_failures(resolved: _ResolvedPack) -> Iterator[Failure]:
    """Each (role, relation) pair a step group writes twice, once each."""

    for intent in resolved.pack.intents:
        for number, group in enumerate(_step_groups(intent)):
            doubled = set[tuple[str, str]]()
            # Only one alternative of each `one_of` runs, so the steps of
            # every choice are counted apart.
            for steps in product(*map(_choices, group)):
                writes = Counter(
                    pair
                    for chosen in steps
                    for step in chosen
                    for pair in _writes(step, resolved)
                )
                doubled |= {pair for pair, count in writes.items() if count > 1}

            for role, relation in sorted(doubled):
                yield Failure(
                    Check.NO_PAIR_WRITTEN_TWICE,
                    (intent.name, f"step group {number}", role, relation),
                )


def _step_groups(intent: Intent) -> list[list[IntentStep]]:
    """The intent's steps, split where a windowed step waits for a session."""

    groups: list[list[IntentStep]] = []

    # A step declaring any part of a window was meant for a later session,
    # so a malformed window is the window check's alone to report.
    for step in intent.steps:
        if not _unwindowed(step) or not groups:
            groups.append([])
        groups[-1].append(step)

    return groups


def _choices(step: IntentStep) -> tuple[tuple[Step, ...], ...]:
    """The steps that may run for this one: one alternative's, or itself."""

    # A `one_of` with no alternative is the `one_of` check's to report.
    if isinstance(step, OneOf):
        return tuple(alternative.steps for alternative in step.alternatives)

    return ((step,),)


def _writes(step: Step, resolved: _ResolvedPack) -> Iterator[tuple[str, str]]:
    """The (role, relation) pairs the step writes, none for a READ."""

    if not isinstance(step, EventStep):
        return

    # A step of the wrong shape is the step fit check's to report.
    match resolved.action_types[step.action_type]:
        case InitAction(referent_type=entity_type) if step.creates is not None:
            for relation in resolved.blocks[entity_type].relations:
                yield step.creates, relation
        case MutateAction(relation=relation) if step.referent is not None:
            yield step.referent, relation


def _live_cap_failures(resolved: _ResolvedPack) -> Iterator[Failure]:
    """Each type whose live-cap range is empty or allows no entity."""

    for entity_type, bounds in resolved.pack.live_caps.items():
        if bounds is None:
            continue

        lo, hi = bounds
        if not 1 <= lo <= hi:
            yield Failure(Check.LIVE_CAP_RANGE_WELL_FORMED, (entity_type,))


def _unused_action_type_failures(resolved: _ResolvedPack) -> Iterator[Failure]:
    """Each ActionType no intent's event step names, in a behaviour pack."""

    # A pack with no behaviour block, such as a test fixture, has no errands
    # to use its ActionTypes in.
    if resolved.pack.behaviour is None:
        return

    used = {
        step.action_type
        for intent in resolved.pack.intents
        for step in intent.every_step()
        if isinstance(step, EventStep)
    }

    for typed in resolved.actions.values():
        for action in typed:
            if action.name not in used:
                yield Failure(Check.EVERY_ACTION_TYPE_USED, (action.name,))


def _grid_cell_failures(resolved: _ResolvedPack) -> Iterator[Failure]:
    """Each way a behaviour pack can build no conflict, so no grid cell."""

    pack = resolved.pack
    # A pack with no behaviour block has no intents, so no framings.
    if pack.behaviour is None:
        return

    sources = pack.dialogue.sources
    authorities = [source.authority for source in sources]
    has_document = any(source.kind is SourceKind.DOCUMENT for source in sources)
    # One document twice is two messages, so it pairs with itself.
    if not has_document and len(set(authorities)) == len(authorities):
        yield Failure(
            Check.EVERY_GRID_CELL_BUILDABLE,
            ("no pair of sources has equal authority",),
        )

    owners = owners_speakers(_speakers(pack), pack.dialogue.owner)
    # A conflict is drawn between two writers of one value relation, and
    # every MUTATE writes one, a status move included.
    framed = framings(pack, resolved.action_types)
    contestable = any(
        framing.source not in owners
        for action in resolved.action_types.values()
        if isinstance(action, MutateAction)
        for framing in framed[action.name]
    )
    if not contestable:
        yield Failure(
            Check.EVERY_GRID_CELL_BUILDABLE,
            ("no value relation is stated by another source",),
        )


def framings(
    pack: Pack, action_names: Iterable[str]
) -> Mapping[str, tuple[Framing, ...]]:
    """Per ActionType, the distinct ways the pack's intent steps frame it."""

    # Read only past name resolution, so every step's ActionType is named.
    # Dicts as ordered sets, so the framings keep the order first written.
    found: dict[str, dict[Framing, None]] = {name: {} for name in action_names}
    dialogue = pack.dialogue
    speakers = tuple(_speakers(pack))

    # A READ is the core's, so a `DisclosureStep` frames no ActionType.
    for intent in pack.intents:
        for step in intent.every_step():
            if isinstance(step, EventStep):
                source = default_source(
                    step.initiator, step.source, speakers, dialogue.sources
                )
                framing = Framing(step.initiator, source)
                found[step.action_type][framing] = None

    return {name: tuple(group) for name, group in found.items()}


def _speakers(pack: Pack) -> Iterator[Speaker]:
    """The pack's speakers as the core reads them: an id and an actor."""

    for speaker in pack.dialogue.speakers:
        yield Speaker(speaker.id, speaker.represents)


def terminal_statuses(
    status: str | None, actions: Iterable[ActionType]
) -> frozenset[ValueClass]:
    """The statuses a type's actions can reach but never leave."""

    reached, left = _reached_and_left(status, actions)

    return reached - left


def _type_statuses(
    status: str | None, actions: Iterable[ActionType]
) -> frozenset[ValueClass]:
    """Every status a type's actions start an entity at, reach or leave."""

    reached, left = _reached_and_left(status, actions)

    return reached | left


def _reached_and_left(
    status: str | None, actions: Iterable[ActionType]
) -> tuple[frozenset[ValueClass], frozenset[ValueClass]]:
    """The statuses a type's INITs and moves reach, and those moves leave."""

    if status is None:
        return frozenset(), frozenset()

    reached = set[ValueClass]()
    left = set[ValueClass]()
    for action in actions:
        if isinstance(action, InitAction) and status in action.fixes:
            reached.add(action.fixes[status])
        # A move fixes the status it writes, and gates on those it leaves.
        elif (
            isinstance(action, MutateAction)
            and action.relation == status
            and action.fixes is not None
        ):
            reached.add(action.fixes)
            left |= action.gate[status]

    return frozenset(reached), frozenset(left)


# Per type a role's entity may be of, the statuses it may hold; None for a
# type with no status.
type _HeldStatuses = Mapping[str, frozenset[ValueClass] | None]
# A status move the walk makes on a type: (type, from, to).
type _StatusEdge = tuple[str, ValueClass, ValueClass]


@dataclass(frozen=True)
class _Walked:
    """How far the status walk of an intent got, and what it saw on the way."""

    # Per role bound so far, the statuses its entity may hold; a role not
    # yet created is absent, and steps over it are skipped.
    held: Mapping[str, _HeldStatuses]
    edges: frozenset[_StatusEdge] = frozenset()
    # Each (type, entry status) an INIT step the walk got through starts at.
    entries: frozenset[tuple[str, ValueClass]] = frozenset()

    def __post_init__(self) -> None:
        """Hold the statuses read-only."""

        freeze_fields(self)

    def __or__(self, other: "_Walked") -> "_Walked":
        """Where either walk may have left each role: their statuses joined."""

        # A role one alternative creates and another doesn't is taken as
        # created, so a later step over it is judged as after the one that
        # made it; after the other, the step is skipped.
        held = dict(self.held)
        for role, statuses in other.held.items():
            mine = held.get(role, {})
            held[role] = {
                entity_type: _joined(mine.get(entity_type, frozenset()), theirs)
                for entity_type, theirs in statuses.items()
            } | {
                entity_type: ours
                for entity_type, ours in mine.items()
                if entity_type not in statuses
            }

        return _Walked(
            held,
            self.edges | other.edges,
            self.entries | other.entries,
        )


def _joined(
    one: frozenset[ValueClass] | None, other: frozenset[ValueClass] | None
) -> frozenset[ValueClass] | None:
    """Either set of statuses, None if either type holds none."""

    return None if one is None or other is None else one | other


@dataclass(frozen=True)
class _StatusWalk:
    """The status walk of one intent: where it ended, and its dead step."""

    walked: _Walked
    # Where the first `one_of` no alternative gets through sits, if any.
    dead: tuple[str, ...] | None


def _status_walks(resolved: _ResolvedPack) -> Iterator[_StatusWalk]:
    """The status walk of each intent, in order."""

    for intent in resolved.pack.intents:
        yield _status_walk(intent, resolved)


def _status_walk(intent: Intent, resolved: _ResolvedPack) -> _StatusWalk:
    """Walk the intent's steps in order, until one no choice gets through."""

    walked = _Walked(_bound_statuses(intent, resolved))

    for number, step in enumerate(intent.steps):
        choices = _choices(step)
        # A `one_of` with no alternative is the `one_of` check's to report.
        if not choices:
            continue

        through = [
            after
            for steps in choices
            if (after := _walk_steps(steps, walked, resolved)) is not None
        ]
        if not through:
            # A dead step alone is no `one_of` to report; the catalogue
            # report shows the intent never legal.
            dead = (intent.name, f"step {number}")
            return _StatusWalk(
                walked, dead if isinstance(step, OneOf) else None
            )

        walked = through[0]
        for after in through[1:]:
            walked |= after

    return _StatusWalk(walked, None)


def _bound_statuses(
    intent: Intent, resolved: _ResolvedPack
) -> dict[str, _HeldStatuses]:
    """Per role bound at the start, the statuses its filter lets it hold."""

    held: dict[str, _HeldStatuses] = {}

    for name, types in _role_types(intent, resolved.blocks).items():
        role = intent.roles.get(name)
        if not isinstance(role, Existing | Each):
            continue

        held[name] = {
            entity_type: _filtered_statuses(role.where, entity_type, resolved)
            for entity_type in types
        }

    return held


def _filtered_statuses(
    where: Where | None, entity_type: str, resolved: _ResolvedPack
) -> frozenset[ValueClass] | None:
    """The statuses of the type the filter passes, None if it has none."""

    status = resolved.blocks[entity_type].status
    if status is None:
        return None

    actions = resolved.actions[entity_type]
    if where is None:
        return _type_statuses(status, actions)

    allowed = where.values.get(status, _type_statuses(status, actions))
    if where.live:
        allowed -= terminal_statuses(status, actions)

    return allowed


def _walk_steps(
    steps: Iterable[Step], walked: _Walked, resolved: _ResolvedPack
) -> _Walked | None:
    """Where walking the steps in order leaves each role, None if stuck."""

    for step in steps:
        after = _walk_step(step, walked, resolved)
        if after is None:
            return None
        walked = after

    return walked


def _walk_step(
    step: Step, walked: _Walked, resolved: _ResolvedPack
) -> _Walked | None:
    """Where the step leaves each role, None if a status gate can't pass."""

    # A READ moves no status and has no gate.
    if isinstance(step, DisclosureStep):
        return walked

    held = dict(walked.held)
    edges, entries = set(walked.edges), set(walked.entries)

    # A step of the wrong shape is the step fit check's to report, and one
    # over a role not yet created is skipped.
    match resolved.action_types[step.action_type]:
        case MutateAction() as action if step.referent in held:
            # The entity the step acts on is of the ActionType's type, so
            # only its statuses are gated; a role of no other type fits.
            entity_type = action.referent_type
            of_type = {
                held_type: statuses
                for held_type, statuses in held[step.referent].items()
                if held_type == entity_type
            }
            narrowed = _gated(of_type, action.gate, resolved)
            if narrowed is None:
                return None

            status = resolved.blocks[entity_type].status
            if action.fixes is None or action.relation != status:
                held[step.referent] = narrowed
            else:
                held[step.referent] = {entity_type: frozenset({action.fixes})}
                edges |= {
                    (entity_type, before, action.fixes)
                    for before in narrowed.get(entity_type) or ()
                }

        case InitAction() as action if step.creates is not None:
            for link, role in step.linked_roles.items():
                if role not in held or link not in action.links:
                    continue
                narrowed = _gated(held[role], action.links[link], resolved)
                if narrowed is None:
                    return None
                held[role] = narrowed

            entity_type = action.referent_type
            status = resolved.blocks[entity_type].status
            entry = None if status is None else action.fixes.get(status)
            held[step.creates] = {
                entity_type: None if entry is None else frozenset({entry})
            }
            if entry is not None:
                entries.add((entity_type, entry))

    return _Walked(held, frozenset(edges), frozenset(entries))


def _gated(
    held: _HeldStatuses, gate: Gate, resolved: _ResolvedPack
) -> _HeldStatuses | None:
    """The statuses left once the gate's status condition passes, if it can."""

    narrowed = {
        entity_type: _admitted(
            statuses, gate, resolved.blocks[entity_type].status
        )
        for entity_type, statuses in held.items()
    }

    if held and not any(
        statuses is None or statuses for statuses in narrowed.values()
    ):
        return None

    return narrowed


def _admitted(
    statuses: frozenset[ValueClass] | None, gate: Gate, status: str | None
) -> frozenset[ValueClass] | None:
    """The statuses the gate admits, all of them if it names no status."""

    # Gates on values other than the status are taken to pass.
    if statuses is None or status is None or status not in gate:
        return statuses

    return statuses & gate[status]


def _dead_one_of_failures(resolved: _ResolvedPack) -> Iterator[Failure]:
    """Each `one_of` no alternative of which the status walk gets through."""

    for walk in _status_walks(resolved):
        if walk.dead is not None:
            yield Failure(Check.ONE_OF_HAS_A_WALKABLE_ALTERNATIVE, walk.dead)


def _stuck_status_failures(resolved: _ResolvedPack) -> Iterator[Failure]:
    """Each status the walk reaches from an entry with no way to a terminal."""

    walks = [walk.walked for walk in _status_walks(resolved)]
    edges = {edge for walked in walks for edge in walked.edges}
    entries = {entry for walked in walks for entry in walked.entries}

    for block in resolved.pack.types:
        moves = {
            (before, after)
            for entity_type, before, after in edges
            if entity_type == block.name
        }
        starts = {
            status
            for entity_type, status in entries
            if entity_type == block.name
        }
        terminal = terminal_statuses(block.status, resolved.actions[block.name])

        reached = _reachable(starts, moves)
        stuck = {
            status
            for status in reached
            if not _reachable({status}, moves) & terminal
        }
        for status in sorted(stuck, key=str):
            yield Failure(
                Check.STATUS_REACHES_TERMINAL, (block.name, str(status))
            )


def _reachable(
    starts: Set[ValueClass], moves: Set[tuple[ValueClass, ValueClass]]
) -> frozenset[ValueClass]:
    """The statuses the moves lead to from the starts, the starts included."""

    reached = set(starts)
    frontier = list(starts)

    while frontier:
        status = frontier.pop()
        for before, after in moves:
            if before == status and after not in reached:
                reached.add(after)
                frontier.append(after)

    return frozenset(reached)


def _placed_steps(
    intent: Intent,
) -> Iterator[tuple[tuple[str, ...], Step]]:
    """Each step of the intent, inside alternatives too, after where it sits."""

    for number, step in enumerate(intent.steps):
        where = (intent.name, f"step {number}")
        if isinstance(step, OneOf):
            for place, inner in _alternative_steps(step):
                yield (*where, *place), inner
        else:
            yield where, step


def _sampler_key_failures(
    values: Values, blocks: Mapping[str, TypeBlock]
) -> Iterator[Failure]:
    """The undeclared INITs, types and relations samplers are keyed by."""

    init_types = {
        init.name: block for block in blocks.values() for init in block.inits
    }

    for init, relation in values.init_samplers:
        if init not in init_types or relation not in init_types[init].relations:
            yield _undeclared(init, relation)

    for entity_type, relation in values.step_samplers:
        block = blocks.get(entity_type)
        if block is None or relation not in block.relations:
            yield _undeclared(entity_type, relation)


def _dialogue_failures(dialogue: Dialogue) -> Iterator[Failure]:
    """Undeclared actors among those speakers represent, and the owner."""

    actors = {actor.name for actor in dialogue.actors}

    for speaker in dialogue.speakers:
        if speaker.represents not in actors:
            yield _undeclared(speaker.id, speaker.represents)

    if dialogue.owner not in actors:
        yield _undeclared(dialogue.owner)


def _wording_key_failures(
    pack: Pack, blocks: Mapping[str, TypeBlock]
) -> Iterator[Failure]:
    """Each ActionType, type, relation, link or actor wording keys dangle on."""

    wording = pack.wording
    action_types = _declared_action_types(pack)
    links = {link for block in pack.types for link in block.links}
    actors = {actor.name for actor in pack.dialogue.actors}

    for action_type in sorted(wording.verbs.keys() - action_types):
        yield _undeclared(action_type)
    for entity_type, relation in sorted(wording.noun_phrases):
        block = blocks.get(entity_type)
        if block is None or relation not in block.relations:
            yield _undeclared(entity_type, relation)
    # A type both mentioned and nouned dangles once.
    for entity_type in sorted(
        (wording.mentions.keys() | wording.type_nouns.keys()) - blocks.keys()
    ):
        yield _undeclared(entity_type)
    # A link worded both ways dangles once.
    for link in sorted({link for link, _ in wording.hops} - links):
        yield _undeclared(link)
    for actor in sorted(wording.actor_nouns.keys() - actors):
        yield _undeclared(actor)


def _read_personas(
    pack: Pack,
) -> tuple[dict[str, tuple[Persona, ...]], list[Failure]]:
    """Each speaker's personas by its id, and each persona file failure."""

    personas: dict[str, tuple[Persona, ...]] = {}
    failures: list[Failure] = []

    for speaker in pack.dialogue.speakers:
        names = (speaker.id, str(speaker.personas))
        try:
            personas[speaker.id] = read_personas(pack.folder / speaker.personas)
        except (OSError, UnicodeDecodeError):
            failures.append(Failure(Check.PERSONA_FILE, names))
        except MalformedPersonaFile as malformed:
            failures.extend(
                Failure(Check.PERSONA_FILE, (*names, f"line {number}"))
                for number in malformed.lines
            )

    return personas, failures


def _recipe_failures(resolved: _ResolvedPack) -> Iterator[Failure]:
    """Each relation set never, twice or by the wrong means, once each."""

    pack = resolved.pack

    broken = set[tuple[str, ...]]()
    sampled = set[tuple[str, ...]]()

    for block in pack.types:
        broken |= _move_failures(block)
        for init in block.inits:
            broken |= _init_recipe_failures(init, block)
            sampled |= {
                (init.name, relation)
                for relation, provenance in init.provenance.items()
                if isinstance(provenance, Sampled)
            }

    # One mistake can break both rules, as a dropped `Sampled` leaves its
    # sampler unmatched, so each relation is reported once.
    broken |= sampled ^ pack.values.init_samplers.keys()
    for names in sorted(broken):
        yield Failure(Check.ONE_RECIPE_PER_RELATION, names)


def _move_failures(block: TypeBlock) -> set[tuple[str, ...]]:
    """Moves on a type with no status, and move gates on its status."""

    if block.status is None:
        return {(block.name, move.name) for move in block.status_moves}

    # A move's source statuses are its whole gate on the status.
    return {
        (block.name, move.name, block.status)
        for move in block.status_moves
        if block.status in move.gate
    }


def _init_recipe_failures(init: Init, block: TypeBlock) -> set[tuple[str, ...]]:
    """An INIT's relations set never or twice, or an entry with no status."""

    if block.status is None:
        status = set[str]()
        set_by_entry = set[str]()
    else:
        status = {block.status}
        set_by_entry = status if init.entry is not None else set[str]()

    missing = block.relations.keys() - init.provenance.keys() - set_by_entry
    # The entry status alone sets the status relation, no provenance may.
    doubled = status & init.provenance.keys()
    broken: set[tuple[str, ...]] = {
        (init.name, relation) for relation in missing | doubled
    }

    if block.status is None and init.entry is not None:
        broken.add((init.name,))

    return broken


def _extended(actions: Iterable[ActionType]) -> set[str]:
    """The relations of a type that some of its ActionTypes extend."""

    return {
        action.relation
        for action in actions
        if isinstance(action, MutateAction)
    }


def _inits(actions: Iterable[ActionType]) -> Iterator[InitAction]:
    """The INITs among the ActionTypes."""

    return (action for action in actions if isinstance(action, InitAction))


def _anchor_writer_failures(resolved: _ResolvedPack) -> Iterator[Failure]:
    """Each anchor part that some ActionType extends."""

    pack, actions = resolved.pack, resolved.actions

    for block in pack.types:
        extended = _extended(actions[block.name])
        for part in sorted(extended & set(block.anchor)):
            yield Failure(Check.NO_WRITER_ON_ANCHOR, (block.name, part))


def _derived_writer_failures(resolved: _ResolvedPack) -> Iterator[Failure]:
    """Each relation some INIT derives and some ActionType extends."""

    pack, actions = resolved.pack, resolved.actions

    for block in pack.types:
        block_actions = actions[block.name]
        derived = {
            relation
            for init in _inits(block_actions)
            for relation in init.derives
        }
        # A derived status is already a broken recipe, so it is not reported
        # again here.
        derived.discard(block.status)
        for relation in sorted(_extended(block_actions) & derived):
            yield Failure(Check.NO_WRITER_ON_DERIVED, (block.name, relation))


def _day_offset_writer_failures(resolved: _ResolvedPack) -> Iterator[Failure]:
    """Each relation of class `DayOffset` that some ActionType extends."""

    pack, actions = resolved.pack, resolved.actions

    for block in pack.types:
        for relation in sorted(_extended(actions[block.name])):
            if needs_writing_date(block.relations[relation].cls):
                yield Failure(
                    Check.NO_WRITER_ON_DAY_OFFSET, (block.name, relation)
                )


def _action_name_failures(resolved: _ResolvedPack) -> Iterator[Failure]:
    """Each ActionType name given twice or taken from the core, once each."""

    pack = resolved.pack

    counts = Counter(
        name for block in pack.types for name in block.action_type_names()
    )
    shared = {name for name, count in counts.items() if count > 1}
    core_names = counts.keys() & {READ, CONTEST}

    for name in sorted(shared | core_names):
        yield Failure(Check.DISTINCT_ACTION_TYPE_NAMES, (name,))


def _wording_failures(resolved: _ResolvedPack) -> Iterator[Failure]:
    """Each ActionType, relation, type or actor the wording can't say."""

    pack = resolved.pack

    wording = pack.wording

    for block in pack.types:
        yield from _type_wording_failures(block, wording)
        for action_type in block.action_type_names():
            verb = wording.verbs.get(action_type)
            if verb is None:
                yield Failure(Check.WORDING_COMPLETE, (action_type,))
            elif "referent" not in _slots(verb):
                yield Failure(Check.WORDING_COMPLETE, (action_type, verb))
        for relation, rel in block.relations.items():
            if (
                rel.askable
                and (block.name, relation) not in wording.noun_phrases
            ):
                yield Failure(Check.WORDING_COMPLETE, (block.name, relation))
            if not can_say(rel.cls):
                yield Failure(
                    Check.WORDING_COMPLETE,
                    (block.name, relation, rel.cls.__name__),
                )

    for actor in pack.dialogue.actors:
        if actor.name not in wording.actor_nouns:
            yield Failure(Check.WORDING_COMPLETE, (actor.name,))


def _type_wording_failures(
    block: TypeBlock, wording: Wording
) -> Iterator[Failure]:
    """A type's missing noun, and its missing or ill-fitting mention."""

    mention = wording.mentions.get(block.name)
    if mention is None:
        yield Failure(Check.WORDING_COMPLETE, (block.name, "mention template"))
    elif _slots(mention) != set(block.anchor):
        yield Failure(Check.WORDING_COMPLETE, (block.name, mention))

    if block.name not in wording.type_nouns:
        yield Failure(Check.WORDING_COMPLETE, (block.name, "noun"))


def _slots(template: str) -> set[str]:
    """The names of a template's `{slot}`s, none if its braces don't parse."""

    try:
        return {
            name
            for _, name, _, _ in Formatter().parse(template)
            if name is not None
        }
    except ValueError:
        return set()


def _anchorless_failures(resolved: _ResolvedPack) -> Iterator[Failure]:
    """Each type with no anchor parts."""

    pack = resolved.pack

    for block in pack.types:
        if not block.anchor:
            yield Failure(Check.ANCHOR_ON_EVERY_TYPE, (block.name,))


def _sampler_read_failures(resolved: _ResolvedPack) -> Iterator[Failure]:
    """Each read of a relation not set by the time its sampler draws."""

    return chain(_first_read_failures(resolved), _step_read_failures(resolved))


def _first_read_failures(resolved: _ResolvedPack) -> Iterator[Failure]:
    """Each read of a relation its INIT has not set before the draw."""

    pack, inits = resolved.pack, resolved.inits

    drawn = {name: set[str]() for name in inits}

    for (name, relation), sampler in pack.values.init_samplers.items():
        # What the INIT fixes it writes before any draw.
        set_before = inits[name].fixes.keys() | drawn[name]
        drawn[name].add(relation)

        for read in sorted(_reads(sampler) - set_before):
            yield Failure(
                Check.SAMPLER_READS_WHAT_IS_SET, (name, relation, read)
            )


def _step_read_failures(resolved: _ResolvedPack) -> Iterator[Failure]:
    """Each read, by a step sampler, of a relation its type lacks."""

    pack, blocks = resolved.pack, resolved.blocks

    # Every INIT sets every relation of its type, so at step time each one
    # is set, the stepped relation itself included.
    for (entity_type, relation), sampler in pack.values.step_samplers.items():
        relations = blocks[entity_type].relations
        for read in sorted(_reads(sampler) - relations.keys()):
            yield Failure(
                Check.SAMPLER_READS_WHAT_IS_SET, (entity_type, relation, read)
            )


def _reads(sampler: Block[Any]) -> set[str]:
    """The relations a sampler reads, through every nested `ByValue`."""

    return {read.relation for read in reads(sampler)}


def _pool_failures(resolved: _ResolvedPack) -> Iterator[Failure]:
    """Each pool a sampler names that is missing or of another class."""

    pack, blocks, inits = resolved.pack, resolved.blocks, resolved.inits

    # Each sampler with its key's owner and relation, and the owner's type.
    samplers_by_type = chain(
        (
            (init, relation, sampler, blocks[inits[init].referent_type])
            for (init, relation), sampler in pack.values.init_samplers.items()
        ),
        (
            (entity_type, relation, sampler, blocks[entity_type])
            for (entity_type, relation), sampler in (
                pack.values.step_samplers.items()
            )
        ),
    )

    for owner, relation, sampler, block in samplers_by_type:
        cls = block.relations[relation].cls
        for pool in sorted(pools(sampler)):
            if not _pool_holds(pack.values, pool, cls):
                yield Failure(
                    Check.POOL_OF_THE_RELATIONS_CLASS, (owner, relation, pool)
                )


def _pool_holds(values: Values, name: str, cls: type[ValueClass]) -> bool:
    """Whether the named pool exists and is declared of exactly this class."""

    pool = values.pools.get(name)
    return pool is not None and pool.cls is cls


def _branch_failures(resolved: _ResolvedPack) -> Iterator[Failure]:
    """Each value a `ByValue` can meet with no branch, and each open read."""

    return chain(
        _first_branch_failures(resolved), _step_branch_failures(resolved)
    )


def _first_branch_failures(resolved: _ResolvedPack) -> Iterator[Failure]:
    """Each value a first-value `ByValue` can meet with no branch for it."""

    for broken in _first_branch_gaps(resolved).values():
        for names in sorted(broken):
            yield Failure(Check.BRANCH_FOR_EVERY_VALUE, names)


def _first_branch_gaps(
    resolved: _ResolvedPack,
) -> dict[tuple[str, str], set[tuple[str, ...]]]:
    """Each first-value sampler's `ByValue` gaps, keyed as `init_samplers`."""

    pack, blocks, inits = resolved.pack, resolved.blocks, resolved.inits

    gaps = dict[tuple[str, str], set[tuple[str, ...]]]()
    drawn = {name: set[str]() for name in inits}

    for (name, relation), sampler in pack.values.init_samplers.items():
        init = inits[name]
        block = blocks[init.referent_type]

        # A `ByValue` met twice in one sampler is reported once.
        broken = set[tuple[str, ...]]()
        for read_by in reads(sampler):
            read = read_by.relation
            # A read of what is not yet set is the reads' check to report.
            if read not in init.fixes and read not in drawn[name]:
                continue

            produced = _starts_at(pack, block, init, read)
            if produced is None:
                broken.add((name, relation, read))
                continue

            broken |= {
                (name, relation, read, str(value))
                for value in produced - read_by.branches
            }

        drawn[name].add(relation)
        if broken:
            gaps[name, relation] = broken

    return gaps


def _starts_at(
    pack: Pack, block: TypeBlock, init: InitAction, relation: str
) -> set[ValueClass] | None:
    """What an INIT can start a relation at; None if it is open-ended."""

    # Every branch of the sampler drawing it, whatever the INIT fixes, so a
    # `ByValue` covers all its read relation's sampler can draw.
    held = set[ValueClass]()
    for _, start in starts(pack, block, init, relation, every_branch=True):
        match start:
            case Given(values):
                held |= values
            case Open():
                # A `Range` can give values no branch list names.
                return None
            case Copied():
                # A copied value comes from another entity, perhaps of this
                # type, so it is not followed and adds nothing.
                pass
            case _:
                assert_never(start)

    return held


def _step_branch_failures(resolved: _ResolvedPack) -> Iterator[Failure]:
    """Each value a step `ByValue` can meet with no branch, each open read."""

    for broken in _step_branch_gaps(resolved).values():
        for names in sorted(broken):
            yield Failure(Check.BRANCH_FOR_EVERY_VALUE, names)


def _step_branch_gaps(
    resolved: _ResolvedPack,
) -> dict[tuple[str, str], set[tuple[str, ...]]]:
    """Each step sampler's `ByValue` gaps, keyed as `step_samplers`."""

    pack, actions, blocks = resolved.pack, resolved.actions, resolved.blocks

    gaps = dict[tuple[str, str], set[tuple[str, ...]]]()
    for (entity_type, relation), sampler in pack.values.step_samplers.items():
        block = blocks[entity_type]
        extended = _extended(actions[entity_type])

        # A `ByValue` met twice in one sampler is reported once.
        broken = set[tuple[str, ...]]()
        for read_by in reads(sampler):
            read = read_by.relation
            # A read of a relation the type lacks is the reads' check to
            # report.
            if read not in block.relations:
                continue

            # A value written since its INIT may not be the one it gave, so
            # a step would meet a branch its first value was never held to.
            held = (
                None
                if read in extended
                else _held_at_step(pack, block, actions[entity_type], read)
            )
            if held is None:
                broken.add((entity_type, relation, read))
                continue

            broken |= {
                (entity_type, relation, read, str(value))
                for value in held - read_by.branches
            }

        if broken:
            gaps[entity_type, relation] = broken

    return gaps


def _step_only_failures(resolved: _ResolvedPack) -> Iterator[Failure]:
    """Each first-value sampler with a `Step`, each step one with a `Range`."""

    pack = resolved.pack

    for (name, relation), sampler in pack.values.init_samplers.items():
        if needs_current(sampler):
            yield Failure(Check.STEP_ONLY_IN_STEP_SAMPLERS, (name, relation))

    for (entity_type, relation), sampler in pack.values.step_samplers.items():
        if draws_from_a_range(sampler):
            yield Failure(
                Check.STEP_ONLY_IN_STEP_SAMPLERS, (entity_type, relation)
            )


def _persona_name_failures(resolved: _ResolvedPack) -> Iterator[Failure]:
    """Each persona named as a pool member or inline option is said."""

    pack = resolved.pack

    rendered = {
        say(value).casefold()
        for value in _listed_values(pack.values)
        # A day offset is said as a date counted from the writing date, so
        # it has no one string a name could clash with; a value the core
        # can't say is the wording check's to report.
        if can_say(type(value)) and not needs_writing_date(type(value))
    }

    for speaker in pack.dialogue.speakers:
        for persona in resolved.personas[speaker.id]:
            if persona.name.casefold() in rendered:
                yield Failure(
                    Check.PERSONA_NAMED_LIKE_A_VALUE,
                    (speaker.id, str(speaker.personas), persona.name),
                )


def _listed_values(values: Values) -> Iterator[ValueClass]:
    """Every pool member, and every option of an inline `Choice` list."""

    # The pools themselves, not the names samplers give, so a missing pool
    # is the pools' check to report.
    for pool in values.pools.values():
        yield from pool.members
    for sampler in chain(
        values.init_samplers.values(), values.step_samplers.values()
    ):
        yield from inline_options(sampler)


def _held_at_step(
    pack: Pack,
    block: TypeBlock,
    actions: tuple[ActionType, ...],
    relation: str,
) -> set[ValueClass] | None:
    """What a relation holds when a step meets it; None if open-ended."""

    # Never extended, a relation holds at every step what its INIT gave it.
    held = set[ValueClass]()
    for init in _inits(actions):
        given = _starts_at(pack, block, init, relation)
        if given is None:
            return None
        held |= given

    return held


def _first_value_failures(resolved: _ResolvedPack) -> Iterator[Failure]:
    """Each first value of a stepped relation off its `Step`'s points."""

    pack, actions, blocks = resolved.pack, resolved.actions, resolved.blocks

    # A sampler with a `ByValue` gap is `BRANCH_FOR_EVERY_VALUE`'s to
    # report, as one gap there could put a first value against the wrong
    # branch here.
    first_gaps = _first_branch_gaps(resolved)
    step_gaps = _step_branch_gaps(resolved)

    for (entity_type, relation), step in pack.values.step_samplers.items():
        if (entity_type, relation) in step_gaps:
            continue

        block = blocks[entity_type]
        broken = set[tuple[str, ...]]()
        for init in _inits(actions[entity_type]):
            # A derived relation is never extended, so no `Step` moves it.
            if relation in init.derives:
                continue
            if (init.name, relation) in first_gaps:
                continue
            broken |= {
                (entity_type, relation, init.name, *names)
                for names in _off_the_points(pack, block, init, relation, step)
            }

        for names in sorted(broken):
            yield Failure(Check.FIRST_VALUE_ON_STEP_RANGE, names)


def _off_the_points(
    pack: Pack,
    block: TypeBlock,
    init: InitAction,
    relation: str,
    step: Block[Any],
) -> Iterator[tuple[str, ...]]:
    """Each first value, or first-value range, its `Step` can't move on."""

    # A value is named by itself; a range, its values too many to name, by
    # the values its `Step` was chosen by.
    for read, start in starts(pack, block, init, relation):
        for _, chosen_by, leaf in leaves(step, read, pack, block, init):
            match leaf:
                case samplers.Step(within=within):
                    pass
                case samplers.Choice():
                    # A `Choice` moves to another member of its list, never
                    # off it.
                    continue
                case samplers.Range():
                    # A step sampler drawing from a bare `Range` is
                    # `STEP_ONLY_IN_STEP_SAMPLERS`'s to report.
                    continue
                case _:
                    assert_never(leaf)

            match start:
                case Given(values):
                    for value in values:
                        if within.index_of(value) is None:
                            yield (str(value),)
                case Open(first):
                    if not within.holds_every_point_of(first):
                        yield tuple(map(str, chosen_by))
                case Copied():
                    # A derived relation is never extended, so no caller
                    # asks after a copied one.
                    pass
                case _:
                    assert_never(start)
