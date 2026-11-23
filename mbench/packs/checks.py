import json
import warnings
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
from itertools import chain
from pathlib import Path
from string import Formatter
from typing import Any

from mbench.core.records.log import CONTEST, READ
from mbench.core.values.day_offset import DayOffset
from mbench.core.values.protocol import ValueClass
from mbench.core.values.rendering import say
from mbench.core.values.samplers import (
    ByValue,
    Choice,
    PoolMembers,
    Range,
    Sampler,
    Step,
)
from mbench.packs.declared import (
    Dialogue,
    Init,
    Pack,
    Sampled,
    SpeakerBlock,
    TypeBlock,
    Values,
    Wording,
)
from mbench.packs.spec import (
    ActionType,
    ByType,
    Copy,
    CopyLink,
    InitAction,
    MutateAction,
)

# Per type, the ActionTypes the loader derives from its block.
type ActionsByType = Mapping[str, tuple[ActionType, ...]]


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
    # A warning, not an error: a pack may leave a type out of the world on
    # purpose.
    INIT_ON_EVERY_TYPE = (
        "every type has an INIT; one with none never exists in an empty world"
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


def check_pack(
    pack: Pack, derive: Callable[[TypeBlock], Iterable[ActionType]]
) -> ActionsByType:
    """Refuse a pack breaking a rule, warn of the rest, return ActionTypes."""

    # The checks and the derivation read resolved names, so a dangling one,
    # a type name given twice, or a persona file the pack lacks, stops the
    # load first.
    _resolve_names(pack)
    # Derived once, so the checks and the loaded pack read the same writes.
    actions = {block.name: tuple(derive(block)) for block in pack.types}
    _run_checks(pack, actions)
    _run_warnings(pack)

    return actions


def _resolve_names(pack: Pack) -> None:
    """Refuse a pack naming anything it lacks or twice, persona files too."""

    _refuse(
        chain(
            _type_name_failures(pack),
            _undeclared_names(pack),
            _persona_failures(pack),
        )
    )


def _run_checks(pack: Pack, actions: ActionsByType) -> None:
    """Refuse a pack, its names resolved, that breaks a structural rule."""

    _refuse(
        chain(
            _recipe_failures(pack),
            _anchor_writer_failures(pack, actions),
            _derived_writer_failures(pack, actions),
            _day_offset_writer_failures(pack, actions),
            _action_name_failures(pack),
            _sampler_read_failures(pack, actions),
            _pool_failures(pack),
            _branch_failures(pack, actions),
            _step_only_failures(pack),
            _first_value_failures(pack, actions),
            _persona_name_failures(pack),
            _wording_failures(pack),
            _anchorless_failures(pack),
        )
    )


def _run_warnings(pack: Pack) -> None:
    """Warn of each type, in a pack that passed its checks, with no INIT."""

    for block in pack.types:
        if not block.inits:
            failure = Failure(Check.INIT_ON_EVERY_TYPE, (block.name,))
            # Past this function, `check_pack` and the loader, so the
            # warning points at the line loading the pack.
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


def _undeclared_names(pack: Pack) -> Iterator[Failure]:
    """Each name the pack uses but never declares."""

    blocks = {block.name: block for block in pack.types}

    for block in pack.types:
        yield from _block_failures(block, blocks)
    yield from _sampler_key_failures(pack.values, blocks)
    yield from _dialogue_failures(pack.dialogue)
    yield from _wording_key_failures(pack, blocks)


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
    action_types = {
        name for block in pack.types for name in block.action_type_names()
    }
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


def _persona_failures(pack: Pack) -> Iterator[Failure]:
    """Each persona file missing, and each line of one not a persona."""

    for speaker in pack.dialogue.speakers:
        yield from _persona_file_failures(pack.folder, speaker)


def _persona_file_failures(
    folder: Path, speaker: SpeakerBlock
) -> Iterator[Failure]:
    """The speaker's persona file if unreadable, else each malformed line."""

    names = (speaker.id, str(speaker.personas))
    try:
        text = (folder / speaker.personas).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        yield Failure(Check.PERSONA_FILE, names)
        return

    for number, line in enumerate(text.splitlines(), start=1):
        if not _is_persona(line):
            yield Failure(Check.PERSONA_FILE, (*names, f"line {number}"))


def _is_persona(line: str) -> bool:
    """Whether the line is one JSON object of exactly `name` and `text`."""

    try:
        persona = json.loads(line)
    except json.JSONDecodeError:
        return False

    return (
        isinstance(persona, dict)
        and persona.keys() == {"name", "text"}
        and all(isinstance(field, str) for field in persona.values())
    )


def _recipe_failures(pack: Pack) -> Iterator[Failure]:
    """Each relation set never, twice or by the wrong means, once each."""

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


def _anchor_writer_failures(
    pack: Pack, actions: ActionsByType
) -> Iterator[Failure]:
    """Each anchor part that some ActionType extends."""

    for block in pack.types:
        extended = _extended(actions[block.name])
        for part in sorted(extended & set(block.anchor)):
            yield Failure(Check.NO_WRITER_ON_ANCHOR, (block.name, part))


def _derived_writer_failures(
    pack: Pack, actions: ActionsByType
) -> Iterator[Failure]:
    """Each relation some INIT derives and some ActionType extends."""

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


def _day_offset_writer_failures(
    pack: Pack, actions: ActionsByType
) -> Iterator[Failure]:
    """Each relation of class `DayOffset` that some ActionType extends."""

    for block in pack.types:
        for relation in sorted(_extended(actions[block.name])):
            if issubclass(block.relations[relation].cls, DayOffset):
                yield Failure(
                    Check.NO_WRITER_ON_DAY_OFFSET, (block.name, relation)
                )


def _action_name_failures(pack: Pack) -> Iterator[Failure]:
    """Each ActionType name given twice or taken from the core, once each."""

    counts = Counter(
        name for block in pack.types for name in block.action_type_names()
    )
    shared = {name for name, count in counts.items() if count > 1}
    core_names = counts.keys() & {READ, CONTEST}

    for name in sorted(shared | core_names):
        yield Failure(Check.DISTINCT_ACTION_TYPE_NAMES, (name,))


def _wording_failures(pack: Pack) -> Iterator[Failure]:
    """Each ActionType, relation, type or actor the wording can't say."""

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
            # The core says a day offset as a date, so it needs no hint.
            if not issubclass(rel.cls, DayOffset) and not _has_render_hint(
                rel.cls
            ):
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


def _has_render_hint(cls: type[ValueClass]) -> bool:
    """Whether the class says its values through its own `render()`."""

    return callable(getattr(cls, "render", None))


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


def _anchorless_failures(pack: Pack) -> Iterator[Failure]:
    """Each type with no anchor parts."""

    for block in pack.types:
        if not block.anchor:
            yield Failure(Check.ANCHOR_ON_EVERY_TYPE, (block.name,))


def _sampler_read_failures(
    pack: Pack, actions: ActionsByType
) -> Iterator[Failure]:
    """Each read of a relation not set by the time its sampler draws."""

    return chain(_first_read_failures(pack, actions), _step_read_failures(pack))


def _first_read_failures(
    pack: Pack, actions: ActionsByType
) -> Iterator[Failure]:
    """Each read of a relation its INIT has not set before the draw."""

    inits = _inits_by_name(actions)
    drawn = {name: set[str]() for name in inits}

    for (name, relation), sampler in pack.values.init_samplers.items():
        # What the INIT fixes it writes before any draw.
        set_before = inits[name].fixes.keys() | drawn[name]
        drawn[name].add(relation)

        for read in sorted(_reads(sampler) - set_before):
            yield Failure(
                Check.SAMPLER_READS_WHAT_IS_SET, (name, relation, read)
            )


def _step_read_failures(pack: Pack) -> Iterator[Failure]:
    """Each read, by a step sampler, of a relation its type lacks."""

    blocks = {block.name: block for block in pack.types}

    # Every INIT sets every relation of its type, so at step time each one
    # is set, the stepped relation itself included.
    for (entity_type, relation), sampler in pack.values.step_samplers.items():
        relations = blocks[entity_type].relations
        for read in sorted(_reads(sampler) - relations.keys()):
            yield Failure(
                Check.SAMPLER_READS_WHAT_IS_SET, (entity_type, relation, read)
            )


def _inits_by_name(actions: ActionsByType) -> dict[str, InitAction]:
    """Every type's INITs, by name."""

    return {
        init.name: init for typed in actions.values() for init in _inits(typed)
    }


def _reads(sampler: Sampler[Any]) -> set[str]:
    """The relations a sampler reads, through every nested `ByValue`."""

    return {read.relation for read in sampler.reads()}


def _pool_failures(pack: Pack) -> Iterator[Failure]:
    """Each pool a sampler names that is missing or of another class."""

    blocks = {block.name: block for block in pack.types}
    init_types = {
        init.name: block for block in pack.types for init in block.inits
    }
    # Each sampler with its key's owner and relation, and the owner's type.
    samplers_by_type = chain(
        (
            (init, relation, sampler, init_types[init])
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
        for pool in sorted(sampler.pools()):
            if not _pool_holds(pack.values, pool, cls):
                yield Failure(
                    Check.POOL_OF_THE_RELATIONS_CLASS, (owner, relation, pool)
                )


def _pool_holds(values: Values, name: str, cls: type[ValueClass]) -> bool:
    """Whether the named pool exists and is declared of exactly this class."""

    pool = values.pools.get(name)
    return pool is not None and pool.cls is cls


def _pools_of(values: Values, cls: type[ValueClass]) -> dict[str, PoolMembers]:
    """The pools declared of exactly this class, by name."""

    # A pool the pools' check refuses is left out, so a sampler naming it
    # produces nothing and the one mistake is reported by that check alone.
    return {
        name: pool for name, pool in values.pools.items() if pool.cls is cls
    }


def _branch_failures(pack: Pack, actions: ActionsByType) -> Iterator[Failure]:
    """Each value a `ByValue` can meet with no branch, and each open read."""

    return chain(
        _first_branch_failures(pack, actions),
        _step_branch_failures(pack, actions),
    )


def _first_branch_failures(
    pack: Pack, actions: ActionsByType
) -> Iterator[Failure]:
    """Each value a first-value `ByValue` can meet with no branch for it."""

    blocks = {block.name: block for block in pack.types}
    inits = _inits_by_name(actions)
    drawn = {name: dict[str, Sampler[Any]]() for name in inits}

    for (name, relation), sampler in pack.values.init_samplers.items():
        init = inits[name]
        block = blocks[init.referent_type]

        # A `ByValue` met twice in one sampler is reported once.
        broken = set[tuple[str, ...]]()
        for read_by in sampler.reads():
            read = read_by.relation
            if read in init.fixes:
                produced = frozenset({init.fixes[read]})
            elif read in drawn[name]:
                cls = block.relations[read].cls
                source = drawn[name][read]
                # A `Range` can give values no branch list names.
                if source.draws_from_a_range():
                    broken.add((name, relation, read))
                    continue
                drawn_from = source.producible(_pools_of(pack.values, cls))
                # Open only through a `Step`, which a first-value sampler
                # never holds: `STEP_ONLY_IN_STEP_SAMPLERS` reports it.
                if drawn_from is None:
                    continue
                produced = drawn_from
            else:
                # A read of what is not yet set is the reads' check to report.
                continue

            broken |= {
                (name, relation, read, str(value))
                for value in produced - read_by.branches
            }

        drawn[name][relation] = sampler
        for names in sorted(broken):
            yield Failure(Check.BRANCH_FOR_EVERY_VALUE, names)


def _step_branch_failures(
    pack: Pack, actions: ActionsByType
) -> Iterator[Failure]:
    """Each value a step `ByValue` can meet with no branch, each open read."""

    blocks = {block.name: block for block in pack.types}

    for (entity_type, relation), sampler in pack.values.step_samplers.items():
        block = blocks[entity_type]
        extended = _extended(actions[entity_type])

        # A `ByValue` met twice in one sampler is reported once.
        broken = set[tuple[str, ...]]()
        for read_by in sampler.reads():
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
                else _given_by_inits(pack, block, actions[entity_type], read)
            )
            if held is None:
                broken.add((entity_type, relation, read))
                continue

            broken |= {
                (entity_type, relation, read, str(value))
                for value in held - read_by.branches
            }

        for names in sorted(broken):
            yield Failure(Check.BRANCH_FOR_EVERY_VALUE, names)


def _step_only_failures(pack: Pack) -> Iterator[Failure]:
    """Each first-value sampler with a `Step`, each step one with a `Range`."""

    for (name, relation), sampler in pack.values.init_samplers.items():
        if sampler.needs_current():
            yield Failure(Check.STEP_ONLY_IN_STEP_SAMPLERS, (name, relation))

    for (entity_type, relation), sampler in pack.values.step_samplers.items():
        if sampler.draws_from_a_range():
            yield Failure(
                Check.STEP_ONLY_IN_STEP_SAMPLERS, (entity_type, relation)
            )


def _persona_name_failures(pack: Pack) -> Iterator[Failure]:
    """Each persona named as a pool member or inline option is said."""

    rendered = {
        say(value).casefold()
        for value in _listed_values(pack.values)
        # A day offset is said as a date counted from the writing date, so
        # it has no one string a name could clash with; a value with no
        # render hint is the wording check's to report.
        if _has_render_hint(type(value))
    }

    for speaker in pack.dialogue.speakers:
        # Name resolution already refused a malformed persona file.
        text = (pack.folder / speaker.personas).read_text(encoding="utf-8")
        for line in text.splitlines():
            name = json.loads(line)["name"]
            if name.casefold() in rendered:
                yield Failure(
                    Check.PERSONA_NAMED_LIKE_A_VALUE,
                    (speaker.id, str(speaker.personas), name),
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
        yield from sampler.inline_options()


def _given_by_inits(
    pack: Pack,
    block: TypeBlock,
    actions: tuple[ActionType, ...],
    relation: str,
) -> set[ValueClass] | None:
    """What a relation of a type starts at; None if it is open-ended."""

    held = set[ValueClass]()
    for init in _inits(actions):
        given = _given(pack, block, init, relation)
        if given is None:
            return None
        held |= given

    return held


def _given(
    pack: Pack, block: TypeBlock, init: InitAction, relation: str
) -> frozenset[ValueClass] | None:
    """What an INIT can start a relation at; None if it is open-ended."""

    if relation in init.fixes:
        return frozenset({init.fixes[relation]})

    derivation = init.derives.get(relation)
    if isinstance(derivation, ByType):
        return frozenset(derivation.values.values())
    if derivation is not None:
        # A copied value comes from another entity, perhaps of this type,
        # so it is not followed and adds nothing.
        return frozenset()

    # A sampler missing for its relation is the recipes' check to report.
    first = pack.values.init_samplers.get((init.name, relation))
    if first is None:
        return frozenset()

    return first.producible(
        _pools_of(pack.values, block.relations[relation].cls)
    )


def _first_value_failures(
    pack: Pack, actions: ActionsByType
) -> Iterator[Failure]:
    """Each first value of a stepped relation off its `Step`'s points."""

    blocks = {block.name: block for block in pack.types}
    # A sampler `BRANCH_FOR_EVERY_VALUE` refuses is its to report, as one
    # mistake there could put a first value against the wrong branch here.
    refused_first = {
        failure.names[:2] for failure in _first_branch_failures(pack, actions)
    }
    refused_steps = {
        failure.names[:2] for failure in _step_branch_failures(pack, actions)
    }

    for (entity_type, relation), step in pack.values.step_samplers.items():
        if (entity_type, relation) in refused_steps:
            continue

        block = blocks[entity_type]
        broken = set[tuple[str, ...]]()
        for init in _inits(actions[entity_type]):
            # A derived relation is never extended, so no `Step` moves it.
            if relation in init.derives:
                continue
            if (init.name, relation) in refused_first:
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
    step: Sampler[Any],
) -> Iterator[tuple[str, ...]]:
    """Each first value, or first-value range, its `Step` can't move on."""

    # A value is named by itself; a range, its values too many to name, by
    # the values its `Step` was chosen by.
    for read, start in _starts(pack, block, init, relation):
        for _, chosen_by, leaf in _leaves(step, read, pack, block, init):
            # A `Choice` moves to another member of its list, never off it.
            if not isinstance(leaf, Step):
                continue

            if isinstance(start, Range):
                if not _on_the_points(start, leaf.within):
                    yield tuple(map(str, chosen_by))
                continue

            for value in start:
                if leaf.within.index_of(value) is None:
                    yield (str(value),)


def _starts(
    pack: Pack, block: TypeBlock, init: InitAction, relation: str
) -> Iterator[
    tuple[Mapping[str, ValueClass], Range[Any] | frozenset[ValueClass]]
]:
    """Each range or set of values an INIT starts a relation from, and reads."""

    # What the INIT has read by then: what it fixes, and what its sampler
    # chose a branch by.
    fixes = dict(init.fixes)
    if relation in fixes:
        yield fixes, frozenset({fixes[relation]})
        return

    # A sampler missing for its relation is the recipes' check to report.
    first = pack.values.init_samplers.get((init.name, relation))
    if first is None:
        return

    pools = _pools_of(pack.values, block.relations[relation].cls)
    for read, _, leaf in _leaves(first, fixes, pack, block, init):
        # A `Step` drawing a first value is `STEP_ONLY_IN_STEP_SAMPLERS`'s.
        if isinstance(leaf, Range):
            yield read, leaf
        elif isinstance(leaf, Choice):
            yield read, leaf.producible(pools)


def _leaves(
    sampler: Sampler[Any],
    read: Mapping[str, ValueClass],
    pack: Pack,
    block: TypeBlock,
    init: InitAction,
) -> Iterator[
    tuple[Mapping[str, ValueClass], tuple[ValueClass, ...], Sampler[Any]]
]:
    """Each sampler a draw can end at after an INIT, and the values read."""

    # The values read are given twice: every one so far, by relation, and
    # the ones this sampler's own `ByValue`s chose by, in order. A `ByValue`
    # reading a relation already read takes that value's branch; any other
    # takes each branch for a value the INIT can give it.
    if not isinstance(sampler, ByValue):
        yield read, (), sampler
        return

    relation = sampler.relation
    if relation in read:
        meets: Iterable[ValueClass] = (read[relation],)
    elif relation not in block.relations:
        # A read of a relation the type lacks is the reads' check to report.
        return
    else:
        given = _given(pack, block, init, relation)
        # A copied value may be any the branches name.
        copied = isinstance(init.derives.get(relation), Copy)
        meets = sampler.branches if given is None or copied else given

    for value in meets:
        # A value with no branch is `BRANCH_FOR_EVERY_VALUE`'s to report.
        branch = sampler.branches.get(value)
        if branch is None:
            continue

        branch_read = {**read, relation: value}
        for leaf_read, chosen_by, leaf in _leaves(
            branch, branch_read, pack, block, init
        ):
            yield leaf_read, (value, *chosen_by), leaf


def _on_the_points(first: Range[Any], within: Range[Any]) -> bool:
    """Whether every point of a first-value range is a point of `within`."""

    # `index_of` finds no point for a value of another class.
    return (
        within.index_of(first.at(0)) is not None
        and first.high <= within.high
        and first.step % within.step == 0
    )
