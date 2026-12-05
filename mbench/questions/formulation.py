from dataclasses import dataclass

from mbench.challenge.construction import Anchor, Selector, TargetSpec
from mbench.challenge.cue import CueEvent, CueForm, DatedCue
from mbench.core.answer_schema import AskedRelation
from mbench.core.values.rendering import MONTHS, said_date, say
from mbench.packs.spec import LoadedPack, Wording


@dataclass(frozen=True)
class FormulatedQuestion:
    """A question in words, and the relation it asks on the type holding it."""

    question: str
    # Read off the selector, never the evaluation key, so a Subject's answer
    # schema is built from nothing that holds gold.
    asked: AskedRelation


def formulate(target_spec: TargetSpec, pack: LoadedPack) -> FormulatedQuestion:
    """The question the target spec asks, in the pack's words."""

    wording = pack.wording
    if wording is None:
        raise ValueError("a pack with no wording can't be asked a question")

    selector = target_spec.selector
    asked = AskedRelation(_holder_type(selector), selector.relation)
    relation_phrase = wording.noun_phrases[asked.type, asked.relation].format(
        holder=_holder_phrase(selector, wording)
    )

    cue = target_spec.cue
    # A latest question is in the present tense under every status: a past
    # one would hint the entity is closed or absent. A dated one asks a
    # version, which is past under every status alike.
    question = _capitalised(
        f"what is {relation_phrase}?"
        if cue is None
        else f"what was {relation_phrase} {_cue_phrase(cue, wording)}?"
    )

    return FormulatedQuestion(question, asked)


def _holder_type(selector: Selector) -> str:
    """The type of the entity holding the value: the last hop's end type."""

    if selector.path:
        return selector.path[-1].end_type

    return selector.anchor.type


def _holder_phrase(selector: Selector, wording: Wording) -> str:
    """The words naming the value's holder, built hop by hop from the anchor."""

    phrase = _mention_text(selector.anchor, wording)
    for hop in selector.path:
        noun = wording.type_nouns[hop.end_type]
        override = wording.hops.get((hop.link, hop.direction))
        phrase = (
            f"the {noun} linked to {phrase}"
            if override is None
            else override.format(mention=phrase, noun=noun)
        )

    return phrase


def _mention_text(anchor: Anchor, wording: Wording) -> str:
    """The entity's type's mention template, filled with its anchor's values."""

    return wording.mentions[anchor.type].format(
        **{part: say(value) for part, value in anchor.values.items()}
    )


def _cue_phrase(cue: DatedCue, wording: Wording) -> str:
    """The words naming the session the cue gives, after the relation phrase."""

    match cue.form:
        case CueForm.COARSE:
            month = MONTHS[cue.date.month - 1]
            return f"in the conversation in {month} {cue.date.year}"
        case CueForm.EXACT:
            # One wording whatever the relation phrase ends in: "draws on as
            # of 4 August 2022" never reads "on on".
            return f"as of {said_date(cue.date)}"
        case CueForm.EVENT_OTHER:
            assert cue.event is not None
            return f"when {_event_phrase(cue.event, wording)}"
        case CueForm.EVENT_OWN:
            raise NotImplementedError("an event_own cue is not formulated yet")


def _event_phrase(event: CueEvent, wording: Wording) -> str:
    """The passive words, with no actor, saying another entity's event."""

    # Keyed by what the event wrote, which the graph shows, never by its
    # ActionType, which it doesn't: words a reader of the graph can check.
    entity = event.entity
    assert entity is not None
    referent = _mention_text(entity, wording)

    if event.relation is None:
        return wording.init_phrases[entity.type].format(referent=referent)
    if event.value is not None:
        return wording.status_phrases[entity.type, event.value].format(
            referent=referent
        )

    noun_phrase = wording.noun_phrases[entity.type, event.relation]
    return f"{noun_phrase.format(holder=referent)} was changed"


def _capitalised(text: str) -> str:
    """The text with its first letter capitalised, and nothing else changed."""

    return text[:1].upper() + text[1:]
