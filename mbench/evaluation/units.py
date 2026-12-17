from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from mbench.batch_directory import (
    read_dialogue_twin,
    read_evaluation_key,
    read_graph_twin,
    read_question,
    task_name,
)
from mbench.challenge.construction import EvaluationKey
from mbench.core.llm_client.client import (
    Blocked,
    LlmBlockedError,
    LlmRequest,
    LlmResponse,
    ResponseSchema,
)
from mbench.core.llm_client.recording import Cassette
from mbench.evaluation.conditions import Condition, Material
from mbench.evaluation.evaluation_config import SubjectSettings
from mbench.evaluation.subject_texts import SubjectTexts
from mbench.evaluation.subjects import (
    OneCallReading,
    answer_response_schema,
    subject_for,
)
from mbench.questions.formulation import FormulatedQuestion
from mbench.startup import Benchmark
from mbench.task import BatchParameters, TaskPlace, task_parameters


@dataclass(frozen=True)
class Unit:
    """One task answered by one Subject: an answer file's worth of work."""

    place: TaskPlace
    # The Subject's name in the evaluation config.
    subject: str


def custom_id(unit: Unit, condition: Condition) -> str:
    """The id a request goes into a batch under: task, Subject, condition."""

    return f"{task_name(unit.place)}/{unit.subject}/{condition.value}"


@dataclass(frozen=True)
class EvaluationInputs:
    """What every unit of a batch is asked from: the batch and its texts."""

    benchmark: Benchmark
    texts: SubjectTexts
    batch: Path
    parameters: BatchParameters

    def task(self, place: TaskPlace) -> "AskedTask":
        """The task at that place, its files read once for the units asked."""

        # Read by place, so no task is rebuilt.
        key = read_evaluation_key(self.benchmark, self.batch, place)
        question = read_question(self.batch, place)
        graph = read_graph_twin(self.batch, place)
        dialogue = read_dialogue_twin(self.batch, place)

        return AskedTask(
            key=key,
            question=question,
            schema=answer_response_schema(self.benchmark.pack, question.asked),
            materials={
                condition: condition.material(
                    self.texts, graph, dialogue, key.oracle_sessions
                )
                for condition in Condition
            },
            answer_instruction=self.texts.answer_instruction,
            task_seed=self._task_seed(place),
        )

    def label(self, unit: Unit) -> str:
        """The cassette the unit answers on, named with no file of it read."""

        return _unit_label(self._task_seed(unit.place), unit.subject)

    def _task_seed(self, place: TaskPlace) -> int:
        """The seed of the task at that place, from the batch's parameters."""

        return task_parameters(
            self.parameters.batch_seed, place.cell, place.index
        ).task_seed


@dataclass(frozen=True)
class AskedTask:
    """A task as its Subjects are asked it, under each condition."""

    key: EvaluationKey
    question: FormulatedQuestion
    # What every answer to the question is sent under.
    schema: ResponseSchema
    # What each condition shows, in condition order.
    materials: dict[Condition, Material]
    answer_instruction: str
    # Names the cassettes the task's units answer on.
    task_seed: int

    def unit(self, settings: SubjectSettings) -> "UnitCalls":
        """The calls the Subject makes to answer the task."""

        return UnitCalls(self, settings)


def _unit_label(task_seed: int, subject: str) -> str:
    """The label of the cassette a task's Subject answers on."""

    return f"{task_seed}/evaluate/{subject}"


class UnitCalls:
    """A unit's five calls: built here alone, whichever path makes them."""

    def __init__(self, task: AskedTask, settings: SubjectSettings) -> None:
        """The Subject's calls for the task, built when first asked for."""

        self._task = task
        self._subject = subject_for(settings)
        # One cassette per task and Subject, so no two units share a
        # recording and a Subject added later shares none with those
        # before it.
        self.label = _unit_label(task.task_seed, settings.name)

    @cached_property
    def requests(self) -> dict[Condition, LlmRequest]:
        """The request sent under each condition, in condition order."""

        task = self._task
        return {
            condition: reading.request(
                task.question.question, task.answer_instruction, task.schema
            )
            for condition, reading in self._readings()
        }

    @cached_property
    def sizes(self) -> dict[Condition, int]:
        """Each condition's request size: its messages' UTF-8 bytes."""

        return {
            condition: sum(
                len(message.content.encode("utf-8"))
                for message in request.messages
            )
            for condition, request in self.requests.items()
        }

    def missing(self, cassette: Cassette) -> dict[Condition, LlmRequest]:
        """The requests the cassette holds no recording of, by condition."""

        # All five go in, in order, so two identical requests are told
        # apart by their attempt index as the calls would read them.
        conditions = list(self.requests)
        return {
            conditions[position]: self.requests[conditions[position]]
            for position in cassette.missing(self.requests.values())
        }

    def answers(
        self, cassette: Cassette
    ) -> dict[Condition, LlmResponse | Blocked]:
        """Each condition's response through the cassette, or its block."""

        task = self._task
        outcomes: dict[Condition, LlmResponse | Blocked] = {}
        for condition, reading in self._readings():
            # A block is final for its reading alone, so the unit's other
            # readings go on.
            try:
                outcomes[condition] = reading.answer(
                    task.question.question,
                    task.answer_instruction,
                    task.schema,
                    cassette,
                )
            except LlmBlockedError as error:
                outcomes[condition] = error.blocked

        return outcomes

    def _readings(self) -> Iterator[tuple[Condition, OneCallReading]]:
        """Each condition's reading with its sessions ingested, in order."""

        # One at a time, so a reading is used before the next is opened.
        for condition, material in self._task.materials.items():
            reading = self._subject.open_reading(material.preface)
            for session in material.sessions:
                reading.ingest(session)
            yield condition, reading
