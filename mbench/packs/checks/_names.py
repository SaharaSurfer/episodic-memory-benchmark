from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Set
from dataclasses import dataclass
from itertools import chain

from mbench.packs.checks._steps import placed_steps
from mbench.packs.checks.rules import Check, Failure
from mbench.packs.declared import (
    ANY,
    AnyType,
    Created,
    Dialogue,
    Init,
    InitStep,
    Intent,
    IntentStep,
    MutateStep,
    Pack,
    Step,
    TypeBlock,
    Values,
    Where,
)
from mbench.packs.personas import MalformedPersonaFile, read_personas
from mbench.packs.resolved import role_types
from mbench.packs.spec import (
    ByType,
    Copy,
    CopyLink,
    FromValue,
    Gate,
    Persona,
)


def type_name_failures(pack: Pack) -> Iterator[Failure]:
    """Each type name given to more than one block, once each."""

    counts = Counter(block.name for block in pack.types)

    for name in sorted(name for name, count in counts.items() if count > 1):
        yield Failure(Check.DISTINCT_TYPE_NAMES, (name,))


def intent_name_failures(pack: Pack) -> Iterator[Failure]:
    """Each intent name given to more than one intent, once each."""

    counts = Counter(intent.name for intent in pack.intents)

    for name in sorted(name for name, count in counts.items() if count > 1):
        yield Failure(Check.DISTINCT_INTENT_NAMES, (name,))


def role_declaration_failures(pack: Pack) -> Iterator[Failure]:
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


def step_action_type_failures(pack: Pack) -> Iterator[Failure]:
    """Each event step naming an ActionType no type block declares."""

    declared = _declared_action_types(pack)

    for intent in pack.intents:
        for where, step in placed_steps(intent):
            if (
                isinstance(step, InitStep | MutateStep)
                and step.action_type not in declared
            ):
                yield Failure(
                    Check.STEP_ACTION_TYPE_DECLARED,
                    (*where, step.action_type),
                )


def _declared_action_types(pack: Pack) -> set[str]:
    """The ActionType names the pack's type blocks give."""

    return {name for block in pack.types for name in block.action_type_names()}


def undeclared_names(pack: Pack) -> Iterator[Failure]:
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
        role_blocks = blocks_by_role(role_types(intent, pack), blocks)
        yield from _intent_failures(intent, role_blocks, blocks, declared)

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
    if block.own_date is not None and block.own_date not in block.relations:
        yield _undeclared(block.name, block.own_date)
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
    intent: Intent,
    role_blocks: Mapping[str, tuple[TypeBlock, ...]],
    blocks: Mapping[str, TypeBlock],
    declared: _IntentNames,
) -> Iterator[Failure]:
    """The undeclared types, links, roles, actors and sources of an intent."""

    created = set(intent.created())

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
            _missing(step.uses, roles),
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
        yield from value_failures(where.values, candidates)

    for linker in where.no_live_linkers:
        if linker.entity_type not in blocks:
            yield (linker.entity_type,)
        elif linker.link not in blocks[linker.entity_type].links:
            yield linker.entity_type, linker.link

    if where.of is not None and where.of not in earlier:
        yield (where.of,)


def value_failures(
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


def blocks_by_role(
    types: Mapping[str, str | AnyType], blocks: Mapping[str, TypeBlock]
) -> dict[str, tuple[TypeBlock, ...]]:
    """Per role of a declared type, the type blocks its entity may be of."""

    # A role of any type may be of every type the pack declares.
    return {
        name: tuple(blocks.values())
        if entity_type is ANY
        else (blocks[entity_type],)
        for name, entity_type in types.items()
        if entity_type is ANY or entity_type in blocks
    }


def read_relation(step: IntentStep) -> str | None:
    """The relation the step's ETA reads its lower bound from, if it does."""

    if step.eta is None:
        return None

    lo, _ = step.eta

    return lo.relation if isinstance(lo, FromValue) else None


def _unread_relations(
    step: Step, role_blocks: Mapping[str, tuple[TypeBlock, ...]]
) -> Iterator[str]:
    """The relation an ETA reads, if no type of the role it acts on has it."""

    relation, acted_on = read_relation(step), step.acts_on

    # A step acting on no role, or on a role of an unknown type, is reported
    # by the ETA read check or by its own dangling name.
    if relation is None or acted_on is None or acted_on not in role_blocks:
        return

    if not any(relation in block.relations for block in role_blocks[acted_on]):
        yield relation


def _step_links(step: Step) -> Iterable[str]:
    """The links a step names, none but an INIT's."""

    return step.links if isinstance(step, InitStep) else ()


def _missing(names: Iterable[str], declared: Set[str]) -> Iterator[str]:
    """The names, in order, that are not among those declared."""

    return (name for name in names if name not in declared)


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
    """Each wording key naming nothing the pack declares."""

    wording = pack.wording
    action_types = _declared_action_types(pack)
    links = {link for block in pack.types for link in block.links}

    for action_type in sorted(wording.verbs.keys() - action_types):
        yield _undeclared(action_type)
    for entity_type, relation in sorted(wording.noun_phrases):
        block = blocks.get(entity_type)
        if block is None or relation not in block.relations:
            yield _undeclared(entity_type, relation)
    # A type worded by several tables dangles once.
    worded_types = (
        wording.mentions.keys()
        | wording.type_nouns.keys()
        | wording.init_phrases.keys()
        | {entity_type for entity_type, _ in wording.status_phrases}
    )
    for entity_type in sorted(worded_types - blocks.keys()):
        yield _undeclared(entity_type)
    # A link worded both ways, or by a hop and a link phrase, dangles once.
    hopped = {link for link, _ in wording.hops}
    for link in sorted((hopped | wording.link_phrases.keys()) - links):
        yield _undeclared(link)
    # A noun on a speaker source names something declared, so WORDING_COMPLETE
    # refuses it, not this check.
    actors = {actor.name for actor in pack.dialogue.actors}
    sources = {source.id for source in pack.dialogue.sources}
    for actor in sorted(wording.actor_nouns.keys() - actors):
        yield _undeclared(actor)
    for source in sorted(wording.source_nouns.keys() - sources):
        yield _undeclared(source)


def speaker_personas(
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
