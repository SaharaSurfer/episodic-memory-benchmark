from dataclasses import dataclass

from mbench.challenge.construction import Anchor, Selector, TargetSpec
from mbench.core.answer_schema import AskedRelation
from mbench.core.values.rendering import say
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
    if target_spec.cue is not None:
        raise NotImplementedError("a dated question is not formulated yet")

    selector = target_spec.selector
    asked = AskedRelation(_holder_type(selector), selector.relation)
    relation_phrase = wording.noun_phrases[asked.type, asked.relation].format(
        holder=_holder_phrase(selector, wording)
    )

    # Present tense under every status: a past one would hint the entity is
    # closed or absent.
    question = _capitalised(f"what is {relation_phrase}?")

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


def _capitalised(text: str) -> str:
    """The text with its first letter capitalised, and nothing else changed."""

    return text[:1].upper() + text[1:]
