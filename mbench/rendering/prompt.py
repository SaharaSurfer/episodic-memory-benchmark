from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from mbench.config import BrokerSettings
from mbench.core.llm_client.client import (
    LlmRequest,
    Message,
    ResponseSchema,
    Role,
)
from mbench.packs.spec import LoadedPack, Persona, SourceKind
from mbench.rendering.broker_view import DisclosureView, SessionView
from mbench.rendering.planner import PlannedTurn, TurnKind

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
class FactLine:
    """What a state task says of one value disclosure, in the pack's words."""

    label: str
    # The relation's noun phrase over the entity's mention.
    holder: str
    said: str
    # The noun of the actor who acted.
    actor: str
    # Whether that actor is the one the speaker represents.
    own: bool
    # The pack's verb phrase over the mention; None for a READ, which
    # changed nothing.
    action: str | None
    # The noun of the document that says it; None for a speaker source.
    document: str | None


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
        )

        user = self._user.render(
            date=session.date,
            introducer=_introducer(plan),
            raiser=_raiser(plan, session),
            transcript=transcript,
            speaker=speaker.id,
            kind=turn.kind,
            facts=_fact_lines(turn, session, pack),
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


def _fact_lines(
    turn: PlannedTurn, session: SessionView, pack: LoadedPack
) -> tuple[FactLine, ...]:
    """The fact lines of a state turn's labels; none for another kind."""

    if turn.kind is not TurnKind.STATE:
        return ()

    by_label = {
        disclosure.label: disclosure for disclosure in session.disclosures
    }
    represents = pack.speakers[turn.speaker].represents

    return tuple(
        _fact_line(by_label[label], represents, pack) for label in turn.labels
    )


def _fact_line(
    disclosure: DisclosureView, represents: str, pack: LoadedPack
) -> FactLine:
    """A value disclosure's line, framed by who acted and who says so."""

    assert pack.wording is not None
    wording = pack.wording

    if disclosure.rider or disclosure.said is None:
        raise NotImplementedError(
            f"{disclosure.label} is a rider or a link, which no line says yet"
        )

    entity = disclosure.entity
    frame = disclosure.frame

    return FactLine(
        label=disclosure.label,
        holder=wording.noun_phrases[entity.type, disclosure.relation].format(
            holder=entity.mention
        ),
        said=disclosure.said,
        actor=wording.actor_nouns[frame.initiator],
        own=frame.initiator == represents,
        action=(
            None
            if frame.verb is None
            else frame.verb.format(referent=entity.mention)
        ),
        document=(
            wording.source_nouns[frame.source]
            if frame.source_kind is SourceKind.DOCUMENT
            else None
        ),
    )
