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
        self,
        question: str,
        answer_instruction: str,
        schema: ResponseSchema,
        client: LlmClient,
    ) -> LlmResponse:
        """The client's response to the question, under the instruction."""
        ...


class OneCallReading(Reading, Protocol):
    """A reading that answers in one call, which it can say before sending."""

    def request(
        self, question: str, answer_instruction: str, schema: ResponseSchema
    ) -> LlmRequest:
        """The one request `answer` would send, built without a client."""
        ...


class Subject(Protocol):
    """Whatever is evaluated: a model read whole, or a memory system later."""

    # Sessions come one at a time, so a Subject that keeps a memory as it
    # reads takes the same interface as one that reads the whole history.
    def open_reading(self, preface: Preface | None) -> Reading:
        """A fresh reading, after the preface if the condition has one."""
        ...


class OneCallSubject(Subject, Protocol):
    """A Subject whose readings each answer in one call they can say."""

    # Only such a Subject's calls can be submitted as a batch or measured
    # before they are made.
    def open_reading(self, preface: Preface | None) -> OneCallReading:
        """A fresh reading, after the preface if the condition has one."""
        ...


def subject_for(settings: SubjectSettings) -> OneCallSubject:
    """The Subject the config entry describes."""

    # Every Subject the config lists reads the whole context for now.
    return LongContextSubject(settings)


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

    def __init__(self, settings: SubjectSettings) -> None:
        """Answer as the config entry says."""

        self._settings = settings

    def open_reading(self, preface: Preface | None) -> "_LongContextReading":
        """A reading that keeps what it ingests until it answers."""

        return _LongContextReading(self._settings, preface)


class _LongContextReading:
    """The sessions a long-context Subject has ingested, before its call."""

    def __init__(
        self, settings: SubjectSettings, preface: Preface | None
    ) -> None:
        """Start with no sessions ingested."""

        self._settings = settings
        self._preface = preface
        self._sessions: list[str] = []

    def ingest(self, session: str) -> None:
        """Keep the session's text, for the one message the answer sends."""

        self._sessions.append(session)

    def request(
        self, question: str, answer_instruction: str, schema: ResponseSchema
    ) -> LlmRequest:
        """The one request of the whole context: one user message."""

        material = Material(self._preface, tuple(self._sessions))
        message = user_message(material, question, answer_instruction)

        return LlmRequest(
            model=self._settings.model,
            provider=self._settings.provider,
            messages=(Message(Role.USER, message),),
            sampling=self._settings.sampling,
            response_schema=schema,
        )

    def answer(
        self,
        question: str,
        answer_instruction: str,
        schema: ResponseSchema,
        client: LlmClient,
    ) -> LlmResponse:
        """The response to the reading's one request, as it came."""

        # One call and no retry: an invalid answer is the condition's answer,
        # and only the scorer reads the text.
        return client.complete(
            self.request(question, answer_instruction, schema)
        )
