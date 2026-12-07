from collections.abc import Iterator
from string import Formatter

from mbench.core.values.rendering import can_say, compared_class, say
from mbench.packs.checks._samplers import listed_values
from mbench.packs.checks.rules import Check, Failure
from mbench.packs.declared import Dialogue, TypeBlock
from mbench.packs.resolved import ResolvedPack
from mbench.packs.spec import (
    ActionType,
    InitAction,
    MutateAction,
    PersonasBySpeaker,
    SourceKind,
    Wording,
)


def wording_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each pack name the wording can't say, or names by a noun it mustn't."""

    pack = resolved.pack

    wording = pack.wording

    yield from _link_phrase_failures(pack.types, wording)
    yield from _party_noun_failures(pack.dialogue, wording)

    for block in pack.types:
        actions = resolved.actions[block.name]
        # The core's update phrase names a relation a MUTATE updates by its
        # noun phrase; a move's status has a status phrase instead.
        updated = {
            action.relation
            for action in actions
            if isinstance(action, MutateAction) and action.fixes is None
        }
        yield from _type_wording_failures(block, wording)
        yield from _event_phrase_failures(block.name, actions, wording)
        for action_type in block.action_type_names():
            verb = wording.verbs.get(action_type)
            if verb is None:
                yield Failure(Check.WORDING_COMPLETE, (action_type,))
            elif "referent" not in _slots(verb):
                yield Failure(Check.WORDING_COMPLETE, (action_type, verb))
        for relation, rel in block.relations.items():
            worded = rel.askable or relation in updated
            if worded and (block.name, relation) not in wording.noun_phrases:
                yield Failure(Check.WORDING_COMPLETE, (block.name, relation))
            # An offset relation's values are said as the days they name.
            if not can_say(compared_class(rel.cls)):
                yield Failure(
                    Check.WORDING_COMPLETE,
                    (block.name, relation, rel.cls.__name__),
                )


def _link_phrase_failures(
    blocks: tuple[TypeBlock, ...], wording: Wording
) -> Iterator[Failure]:
    """Each structural link with no link phrase, once however many have it."""

    links = dict.fromkeys(link for block in blocks for link in block.links)
    for link in links:
        if link not in wording.link_phrases:
            yield Failure(Check.WORDING_COMPLETE, (link, "link phrase"))


def _party_noun_failures(
    dialogue: Dialogue, wording: Wording
) -> Iterator[Failure]:
    """Each actor or document source with no noun, each speaker one with one."""

    for actor in dialogue.actors:
        if actor.name not in wording.actor_nouns:
            yield Failure(Check.WORDING_COMPLETE, (actor.name, "actor noun"))

    for source in dialogue.sources:
        named = source.id in wording.source_nouns
        if source.kind is SourceKind.DOCUMENT and not named:
            yield Failure(Check.WORDING_COMPLETE, (source.id, "source noun"))
        elif source.kind is SourceKind.SPEAKER and named:
            yield Failure(
                Check.WORDING_COMPLETE, (source.id, "source noun of a speaker")
            )


def _event_phrase_failures(
    entity_type: str, actions: tuple[ActionType, ...], wording: Wording
) -> Iterator[Failure]:
    """The type's missing or ill-slotted INIT phrase and status phrases."""

    # A move fixes the status it writes. An entry status no move returns to
    # is no move's event, so needs no phrase.
    written = dict.fromkeys(
        action.fixes
        for action in actions
        if isinstance(action, MutateAction) and action.fixes is not None
    )

    if any(isinstance(action, InitAction) for action in actions):
        phrase = wording.init_phrases.get(entity_type)
        if phrase is None:
            yield Failure(Check.WORDING_COMPLETE, (entity_type, "INIT phrase"))
        elif not _one_referent(phrase):
            yield Failure(Check.WORDING_COMPLETE, (entity_type, phrase))

    for status in written:
        phrase = wording.status_phrases.get((entity_type, status))
        if phrase is None:
            yield Failure(Check.WORDING_COMPLETE, (entity_type, str(status)))
        elif not _one_referent(phrase):
            yield Failure(
                Check.WORDING_COMPLETE, (entity_type, str(status), phrase)
            )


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

    return set(_slot_list(template))


def _one_referent(template: str) -> bool:
    """Whether the template's only slot is one `{referent}`."""

    return _slot_list(template) == ["referent"]


def _slot_list(template: str) -> list[str]:
    """A template's `{slot}` names in order, none if its braces don't parse."""

    try:
        return [
            name
            for _, name, _, _ in Formatter().parse(template)
            if name is not None
        ]
    except ValueError:
        return []


def anchorless_failures(resolved: ResolvedPack) -> Iterator[Failure]:
    """Each type with no anchor parts."""

    pack = resolved.pack

    for block in pack.types:
        if not block.anchor:
            yield Failure(Check.ANCHOR_ON_EVERY_TYPE, (block.name,))


def persona_name_failures(
    resolved: ResolvedPack, personas: PersonasBySpeaker
) -> Iterator[Failure]:
    """Each persona named as a pool member or inline option is said."""

    pack = resolved.pack

    rendered = {
        say(value).casefold()
        for value in listed_values(pack.values)
        # The core says no day offset as it is, only the day its node's
        # session names, so it has no one string a name could clash with; a
        # value the core can't say is the wording check's to report.
        if can_say(type(value))
    }

    for speaker in pack.dialogue.speakers:
        for persona in personas[speaker.id]:
            if persona.name.casefold() in rendered:
                yield Failure(
                    Check.PERSONA_NAMED_LIKE_A_VALUE,
                    (speaker.id, str(speaker.personas), persona.name),
                )
