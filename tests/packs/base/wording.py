from dataclasses import replace

from mbench.core.values.protocol import ValueClass
from mbench.packs.declared import Pack
from mbench.packs.spec import Direction, SourceKind, Wording
from tests.packs.base.pack import BASE_PACK, WORDING

# Said of an ActionType, relation, type or status a fixture adds, so a
# fixture breaking another rule doesn't break the wording one too.
VERB = "acted on {referent}"
NOUN_PHRASE = "a value of {holder}"
TYPE_NOUN = "thing"
INIT_PHRASE = "{referent} was made"
STATUS_PHRASE = "{referent} changed state"
LINK_PHRASE = "goes with"
ACTOR_NOUN = "party"
SOURCE_NOUN = "document"

# The anchors the base pack's mention templates were written for.
_BASE_ANCHORS = {block.name: block.anchor for block in BASE_PACK.types}


def worded(pack: Pack) -> Pack:
    """The pack, its wording fitted to exactly what it declares."""

    # Mirrors WORDING_COMPLETE's rule: change this when that rule changes.

    wording = pack.wording
    action_types = [
        name for block in pack.types for name in block.action_type_names()
    ]
    worded_relations = [
        (block.name, relation)
        for block in pack.types
        for relation in block.relations
        if relation not in block.anchor
    ]
    types = {block.name: block.anchor for block in pack.types}
    created = [block.name for block in pack.types if block.inits]
    written = {
        (block.name, move.to)
        for block in pack.types
        if block.status is not None
        for move in block.status_moves
    }
    links = {link for block in pack.types for link in block.links}
    actors = [actor.name for actor in pack.dialogue.actors]
    documents = [
        source.id
        for source in pack.dialogue.sources
        if source.kind is SourceKind.DOCUMENT
    ]

    fitted = Wording(
        verbs={name: wording.verbs.get(name, VERB) for name in action_types},
        noun_phrases={
            key: wording.noun_phrases.get(key, NOUN_PHRASE)
            for key in worded_relations
        },
        mentions={
            name: _fitted_mention(wording, name, anchor)
            for name, anchor in types.items()
        },
        type_nouns={
            name: wording.type_nouns.get(name, TYPE_NOUN) for name in types
        },
        init_phrases={
            name: wording.init_phrases.get(name, INIT_PHRASE)
            for name in created
        },
        status_phrases={
            key: wording.status_phrases.get(key, STATUS_PHRASE)
            for key in written
        },
        link_phrases={
            link: wording.link_phrases.get(link, LINK_PHRASE) for link in links
        },
        actor_nouns={
            actor: wording.actor_nouns.get(actor, ACTOR_NOUN)
            for actor in actors
        },
        source_nouns={
            source: wording.source_nouns.get(source, SOURCE_NOUN)
            for source in documents
        },
        render_examples=wording.render_examples,
        hops={
            key: phrase
            for key, phrase in wording.hops.items()
            if key[0] in links
        },
    )

    return replace(pack, wording=fitted)


def _fitted_mention(
    wording: Wording, entity_type: str, anchor: tuple[str, ...]
) -> str:
    """The type's template if its anchor is the base pack's, else a default."""

    # A fixture changing a type's anchor would otherwise break the mention
    # rule too.
    template = wording.mentions.get(entity_type)
    if template is not None and anchor == _BASE_ANCHORS.get(entity_type):
        return template

    return " ".join(["the thing", *(f"{{{part}}}" for part in anchor)])


def with_wording(wording: Wording) -> Pack:
    """The base pack with this wording block."""

    return replace(BASE_PACK, wording=wording)


def with_verb(action_type: str, verb: str) -> Pack:
    """The base pack whose wording words this ActionType by this verb."""

    verbs = {**WORDING.verbs, action_type: verb}

    return with_wording(replace(WORDING, verbs=verbs))


def with_noun_phrases(*phrases: tuple[str, str, str]) -> Pack:
    """The base pack whose wording adds these (type, relation, phrase)."""

    noun_phrases = {
        **WORDING.noun_phrases,
        **{
            (entity_type, relation): phrase
            for entity_type, relation, phrase in phrases
        },
    }

    return with_wording(replace(WORDING, noun_phrases=noun_phrases))


def with_hops(*hops: tuple[str, Direction, str]) -> Pack:
    """The base pack whose wording adds these (link, direction, phrase)."""

    worded_hops = {
        **WORDING.hops,
        **{(link, direction): phrase for link, direction, phrase in hops},
    }

    return with_wording(replace(WORDING, hops=worded_hops))


def with_link_phrases(*phrases: tuple[str, str]) -> Pack:
    """The base pack whose wording adds these (link, phrase)."""

    link_phrases = {**WORDING.link_phrases, **dict(phrases)}

    return with_wording(replace(WORDING, link_phrases=link_phrases))


def without_link_phrase(link: str) -> Pack:
    """The base pack whose wording has no phrase for this link."""

    link_phrases = {
        name: phrase
        for name, phrase in WORDING.link_phrases.items()
        if name != link
    }

    return with_wording(replace(WORDING, link_phrases=link_phrases))


def with_actor_nouns(*nouns: tuple[str, str]) -> Pack:
    """The base pack whose wording adds these (actor, noun)."""

    actor_nouns = {**WORDING.actor_nouns, **dict(nouns)}

    return with_wording(replace(WORDING, actor_nouns=actor_nouns))


def without_actor_noun(actor: str) -> Pack:
    """The base pack whose wording has no noun for this actor."""

    actor_nouns = {
        name: noun
        for name, noun in WORDING.actor_nouns.items()
        if name != actor
    }

    return with_wording(replace(WORDING, actor_nouns=actor_nouns))


def with_source_nouns(*nouns: tuple[str, str]) -> Pack:
    """The base pack whose wording adds these (source, noun)."""

    source_nouns = {**WORDING.source_nouns, **dict(nouns)}

    return with_wording(replace(WORDING, source_nouns=source_nouns))


def without_source_noun(source: str) -> Pack:
    """The base pack whose wording has no noun for this source."""

    source_nouns = {
        name: noun
        for name, noun in WORDING.source_nouns.items()
        if name != source
    }

    return with_wording(replace(WORDING, source_nouns=source_nouns))


def with_init_phrase(entity_type: str, phrase: str) -> Pack:
    """The base pack whose wording says this type's creation by this phrase."""

    init_phrases = {**WORDING.init_phrases, entity_type: phrase}

    return with_wording(replace(WORDING, init_phrases=init_phrases))


def with_status_phrase(
    entity_type: str, status: ValueClass, phrase: str
) -> Pack:
    """The base pack whose wording says reaching this status by this phrase."""

    status_phrases = {**WORDING.status_phrases, (entity_type, status): phrase}

    return with_wording(replace(WORDING, status_phrases=status_phrases))


def without_verbs(*action_types: str) -> Pack:
    """The base pack whose wording has no verb for these ActionTypes."""

    verbs = {
        name: verb
        for name, verb in WORDING.verbs.items()
        if name not in action_types
    }

    return with_wording(replace(WORDING, verbs=verbs))


def without_noun_phrase(entity_type: str, relation: str) -> Pack:
    """The base pack whose wording has no noun phrase for this relation."""

    noun_phrases = {
        key: phrase
        for key, phrase in WORDING.noun_phrases.items()
        if key != (entity_type, relation)
    }

    return with_wording(replace(WORDING, noun_phrases=noun_phrases))


def without_init_phrase(entity_type: str) -> Pack:
    """The base pack whose wording has no INIT phrase for this type."""

    init_phrases = {
        name: phrase
        for name, phrase in WORDING.init_phrases.items()
        if name != entity_type
    }

    return with_wording(replace(WORDING, init_phrases=init_phrases))


def without_status_phrase(entity_type: str, status: ValueClass) -> Pack:
    """The base pack whose wording has no phrase for reaching this status."""

    status_phrases = {
        key: phrase
        for key, phrase in WORDING.status_phrases.items()
        if key != (entity_type, status)
    }

    return with_wording(replace(WORDING, status_phrases=status_phrases))


def with_mention(entity_type: str, template: str) -> Pack:
    """The base pack whose wording mentions this type by this template."""

    mentions = {**WORDING.mentions, entity_type: template}

    return with_wording(replace(WORDING, mentions=mentions))


def with_type_noun(entity_type: str, noun: str) -> Pack:
    """The base pack whose wording words this type by this noun."""

    type_nouns = {**WORDING.type_nouns, entity_type: noun}

    return with_wording(replace(WORDING, type_nouns=type_nouns))


def without_mention(entity_type: str) -> Pack:
    """The base pack whose wording has no mention template for this type."""

    mentions = {
        name: template
        for name, template in WORDING.mentions.items()
        if name != entity_type
    }

    return with_wording(replace(WORDING, mentions=mentions))


def without_type_noun(entity_type: str) -> Pack:
    """The base pack whose wording has no noun for this type."""

    type_nouns = {
        name: noun
        for name, noun in WORDING.type_nouns.items()
        if name != entity_type
    }

    return with_wording(replace(WORDING, type_nouns=type_nouns))
