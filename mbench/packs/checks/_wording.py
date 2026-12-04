from collections.abc import Iterator
from string import Formatter

from mbench.core.values.rendering import can_say, compared_class, say
from mbench.packs.checks._samplers import listed_values
from mbench.packs.checks.rules import Check, Failure, PersonasBySpeaker
from mbench.packs.declared import (
    TypeBlock,
    Wording,
)
from mbench.packs.resolved import ResolvedPack


def wording_failures(resolved: ResolvedPack) -> Iterator[Failure]:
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
            # An offset relation's values are said as the days they name.
            if not can_say(compared_class(rel.cls)):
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
