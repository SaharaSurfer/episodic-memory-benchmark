from typing import Protocol

from mbench.core.answer_schema import (
    AskedRelation,
    answer_class,
    answer_schema,
)
from mbench.core.llm_client.client import (
    LlmClient,
    LlmRequest,
    LlmResponse,
    Message,
    ResponseSchema,
    Role,
)
from mbench.evaluation.conditions import Material, Preface, user_message
from mbench.evaluation.evaluation_config import SubjectSettings
from mbench.packs.spec import LoadedPack


class Reading(Protocol):
    """One task under one condition: sessions taken in, then one answer."""

    def ingest(self, session: str) -> None:
        """Take in the next session's text, sessions coming in index order."""
        ...

    def answer(
        self, question: str, answer_instruction: str, schema: ResponseSchema
    ) -> LlmResponse:
        """The client's response to the question, under the instruction."""
        ...


class Subject(Protocol):
    """Whatever is evaluated: a model read whole, or a memory system later."""

    # Sessions come one at a time, so a Subject that keeps a memory as it
    # reads takes the same interface as one that reads the whole history.
    def open_reading(self, preface: Preface | None) -> Reading:
        """A fresh reading, after the preface if the condition has one."""
        ...


def answer_response_schema(
    pack: LoadedPack, asked: AskedRelation
) -> ResponseSchema:
    """The response schema an answer to the asked relation is sent under."""

    # Built per call and never saved, so a scorer fix needs no rebuild.
    return ResponseSchema(
        name="answer", schema=answer_schema(answer_class(pack, asked))
    )


class LongContextSubject:
    """A Subject that reads the whole context in one call to its model."""

    def __init__(self, settings: SubjectSettings, client: LlmClient) -> None:
        """Answer as the config entry says, through the client."""

        self._settings = settings
        self._client = client

    def open_reading(self, preface: Preface | None) -> "_LongContextReading":
        """A reading that keeps what it ingests until it answers."""

        return _LongContextReading(self._settings, self._client, preface)


class _LongContextReading:
    """The sessions a long-context Subject has ingested, before its call."""

    def __init__(
        self,
        settings: SubjectSettings,
        client: LlmClient,
        preface: Preface | None,
    ) -> None:
        """Start with no sessions ingested."""

        self._settings = settings
        self._client = client
        self._preface = preface
        self._sessions: list[str] = []

    def ingest(self, session: str) -> None:
        """Keep the session's text, for the one message the answer sends."""

        self._sessions.append(session)

    def answer(
        self, question: str, answer_instruction: str, schema: ResponseSchema
    ) -> LlmResponse:
        """The response to one request of the whole context, as it came."""

        material = Material(self._preface, tuple(self._sessions))
        request = long_context_request(
            self._settings, material, question, answer_instruction, schema
        )

        # One call and no retry: an invalid answer is the condition's answer,
        # and only the scorer reads the text.
        return self._client.complete(request)


def long_context_request(
    settings: SubjectSettings,
    material: Material,
    question: str,
    answer_instruction: str,
    schema: ResponseSchema,
) -> LlmRequest:
    """The one request a long-context Subject sends to answer under material."""

    message = user_message(material, question, answer_instruction)

    return LlmRequest(
        model=settings.model,
        provider=settings.provider,
        messages=(Message(Role.USER, message),),
        sampling=settings.sampling,
        response_schema=schema,
    )
