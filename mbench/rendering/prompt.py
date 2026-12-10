from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from mbench.config import BrokerSettings
from mbench.core.llm_client.client import (
    LlmRequest,
    Message,
    ResponseSchema,
    Role,
)
from mbench.packs.spec import LoadedPack, Persona, SourceKind, Wording
from mbench.rendering.broker_view import DisclosureView, SessionView
from mbench.rendering.checks import Rejection, SoftRejection
from mbench.rendering.planner import (
    PlannedTurn,
    TurnKind,
    double_disclosures,
)

# Every text the broker sends, as core text: each pack word comes in
# through a slot.
TEMPLATES = Path(__file__).with_name("templates")

# The same for every call: a turn and the labels of the facts it states.
TURN_SCHEMA = ResponseSchema(
    name="turn",
    schema={
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "cited": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["text", "cited"],
        "additionalProperties": False,
    },
)


@dataclass(frozen=True)
class SaidTurn:
    """A turn accepted earlier in the session, as the transcript shows it."""

    speaker: str
    text: str


@dataclass(frozen=True)
class Naming:
    """A state turn's riders, stated by naming their entity in full."""

    labels: tuple[str, ...]
    mention: str


@dataclass(frozen=True)
class Linked:
    """What a link disclosure says: its entity is linked to a target."""

    # The mention of the link's entity.
    mention: str
    phrase: str
    # The target's mention, and its anchor parts as said.
    target: str
    parts: tuple[str, ...]


@dataclass(frozen=True)
class Half:
    """Which source gives one half of a double disclosure."""

    # The document's noun; a speaker source's id, since the prompt names
    # speakers by their ids and a speaker has no noun.
    source: str
    # Whether both halves have this one source, so they are told apart as
    # the first and the second rather than by their sources.
    shared: bool
    first: bool


@dataclass(frozen=True)
class FactLine:
    """What a state task says of one disclosure, in the pack's words."""

    label: str
    # The relation's noun phrase over the entity's mention, and the value as
    # said; both None for a link.
    holder: str | None
    said: str | None
    # None for a value.
    link: Linked | None
    # The noun of the actor who acted.
    actor: str
    # Whether that actor is the one the speaker represents.
    own: bool
    # The pack's verb phrase over the mention; None for a READ, which
    # changed nothing.
    action: str | None
    # The noun of the document that says it; None for a speaker source.
    document: str | None
    # Which source gives it, when it is half of a double disclosure.
    half: Half | None


@dataclass(frozen=True)
class Topic:
    """What a raise asks about of one disclosure, naming no value."""

    # The mention of the disclosure's entity.
    mention: str
    # The link's phrase, asked as what the entity is linked to; None for a
    # value.
    link: str | None
    # The relation's noun phrase over the mention; None for a link or a
    # rider, whose entity's mention is the topic.
    holder: str | None


def prompt_templates(folder: Path = TEMPLATES) -> Environment:
    """The templates of the folder, a slot left unfilled raising."""

    return Environment(
        loader=FileSystemLoader(folder),
        undefined=StrictUndefined,
        keep_trailing_newline=True,
        autoescape=False,
        trim_blocks=True,
        lstrip_blocks=True,
    )


class TurnRequests:
    """Builds a planned turn's request, with `[broker]`'s values bound."""

    def __init__(self, settings: BrokerSettings) -> None:
        """Bind the model, provider and sampling, and load the templates."""

        self._settings = settings
        environment = prompt_templates()
        self._system = environment.get_template("system.j2")
        self._user = environment.get_template("user.j2")
        self._retry = environment.get_template("retry.j2")

    def request(
        self,
        turn: PlannedTurn,
        *,
        session: SessionView,
        plan: Sequence[PlannedTurn],
        pack: LoadedPack,
        personas: Mapping[str, Persona],
        transcript: Sequence[SaidTurn],
    ) -> LlmRequest:
        """The turn's call: its speaker's system message, then its task."""

        if pack.wording is None:
            raise ValueError("the pack has no wording for the broker to read")
        if pack.occasion is None:
            raise ValueError("the pack gives no occasion for the broker")

        speaker = pack.speakers[turn.speaker]
        other = next(
            other for other in pack.speakers.values() if other.id != speaker.id
        )
        persona = personas[speaker.id]
        # Read from the speaker, the pack and the persona only, so it is the
        # same for every turn of the speaker in the session.
        system = self._system.render(
            role=speaker.role,
            other_role=other.role,
            name=persona.name,
            persona=persona.text,
            examples=pack.wording.render_examples,
            # A conflict's acknowledgement is planned exactly when the
            # session holds one.
            conflict=any(each.kind is TurnKind.NOTICE for each in plan),
        )

        user = self._user.render(
            date=session.date,
            occasion=pack.occasion,
            introducer=_introducer(plan),
            raiser=_raiser(plan, session),
            transcript=transcript,
            speaker=speaker.id,
            asks=speaker.asks,
            kind=turn.kind,
            naming=_naming(turn, session),
            facts=_fact_lines(turn, session, pack),
            about=turn.about,
            topics=_topics(turn, session, pack),
            brief=turn.brief,
            lead=turn.lead,
            purpose_first=turn.purpose_first,
        )

        return LlmRequest(
            model=self._settings.model,
            provider=self._settings.provider,
            messages=(
                Message(Role.SYSTEM, system),
                Message(Role.USER, user),
            ),
            sampling=self._settings.sampling,
            response_schema=TURN_SCHEMA,
        )

    def retry(
        self,
        first: LlmRequest,
        reply: str,
        rejection: Rejection | SoftRejection,
    ) -> LlmRequest:
        """The turn's first request, then the rejected reply and why."""

        # Built from the first request, so only the last rejected reply is
        # shown, never the ones before it. A soft rejection is asked again
        # the same way, with its own sentence.
        feedback = self._retry.render(
            reason=rejection.reason.value,
            detail=rejection.detail,
            stray_numbers=isinstance(rejection, Rejection)
            and rejection.stray_numbers,
        )

        return replace(
            first,
            messages=(
                *first.messages,
                Message(Role.ASSISTANT, reply),
                Message(Role.USER, feedback),
            ),
        )


def _introducer(plan: Sequence[PlannedTurn]) -> str | None:
    """The speaker who greets first, None for a session with no intro."""

    return next(
        (turn.speaker for turn in plan if turn.kind is TurnKind.INTRO), None
    )


def _raiser(plan: Sequence[PlannedTurn], session: SessionView) -> str:
    """The speaker of the session's first turn about a disclosure."""

    # Read from the plan, not the first disclosure's initiator, so the
    # opener names who speaks first about it: a listener's raise comes
    # before the stater's turn when the stater spoke just before.
    for turn in plan:
        if turn.labels:
            return turn.speaker

    raise ValueError(f"the plan of {session.label} raises no topic")


def _topics(
    turn: PlannedTurn, session: SessionView, pack: LoadedPack
) -> tuple[Topic, ...]:
    """What a raise asks about, each thing once; none for another kind."""

    if turn.kind is not TurnKind.RAISE:
        return ()

    assert pack.wording is not None
    wording = pack.wording
    by_label = {
        disclosure.label: disclosure for disclosure in session.disclosures
    }

    topics: dict[Topic, None] = {}
    for label in turn.labels:
        disclosure = by_label[label]
        entity = disclosure.entity
        if disclosure.rider:
            topic = Topic(entity.mention, link=None, holder=None)
        elif disclosure.target is not None:
            topic = Topic(
                entity.mention,
                link=wording.link_phrases[disclosure.relation],
                holder=None,
            )
        else:
            topic = Topic(
                entity.mention,
                link=None,
                holder=_holder(disclosure, wording),
            )
        topics[topic] = None

    return tuple(topics)


def _naming(turn: PlannedTurn, session: SessionView) -> Naming | None:
    """A state turn's riders, said by naming their entity; None for none."""

    if turn.kind is not TurnKind.STATE or not turn.riders:
        return None

    by_label = {
        disclosure.label: disclosure for disclosure in session.disclosures
    }

    return Naming(turn.riders, by_label[turn.riders[0]].entity.mention)


def _fact_lines(
    turn: PlannedTurn, session: SessionView, pack: LoadedPack
) -> tuple[FactLine, ...]:
    """The fact lines of a state turn's labels, except its riders."""

    if turn.kind is not TurnKind.STATE:
        return ()

    by_label = {
        disclosure.label: disclosure for disclosure in session.disclosures
    }
    doubles = double_disclosures(session)
    represents = pack.speakers[turn.speaker].represents

    return tuple(
        _fact_line(by_label[label], doubles.get(label), represents, pack)
        for label in turn.labels
        if label not in turn.riders
    )


def _fact_line(
    disclosure: DisclosureView,
    double: tuple[DisclosureView, DisclosureView] | None,
    represents: str,
    pack: LoadedPack,
) -> FactLine:
    """A disclosure's line, framed by who acted and who says so."""

    assert pack.wording is not None
    wording = pack.wording

    entity = disclosure.entity
    frame = disclosure.frame
    target = disclosure.target
    document = _source_noun(disclosure, wording)

    return FactLine(
        label=disclosure.label,
        holder=None if target is not None else _holder(disclosure, wording),
        said=disclosure.said,
        link=(
            None
            if target is None
            else Linked(
                mention=entity.mention,
                phrase=wording.link_phrases[disclosure.relation],
                target=target.mention,
                parts=target.anchor_parts,
            )
        ),
        actor=wording.actor_nouns[frame.initiator],
        own=frame.initiator == represents,
        action=(
            None
            if frame.verb is None
            else frame.verb.format(referent=entity.mention)
        ),
        document=document,
        half=(
            None
            if double is None
            else Half(
                source=frame.source if document is None else document,
                shared=double[0].frame.source == double[1].frame.source,
                first=double[0] is disclosure,
            )
        ),
    )


def _source_noun(disclosure: DisclosureView, wording: Wording) -> str | None:
    """The noun of the document that says it; None for a speaker source."""

    frame = disclosure.frame
    if frame.source_kind is not SourceKind.DOCUMENT:
        return None

    return wording.source_nouns[frame.source]


def _holder(disclosure: DisclosureView, wording: Wording) -> str:
    """The relation's noun phrase over the entity's mention."""

    entity = disclosure.entity

    return wording.noun_phrases[entity.type, disclosure.relation].format(
        holder=entity.mention
    )
