import json
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import cast

from mbench.batch_directory import (
    batch_file,
    cell_name,
    place_name,
    read_dialogue_twin,
    read_evaluation_key,
    read_graph_twin,
    read_question,
)
from mbench.core.llm_client.client import LlmResponse
from mbench.core.llm_client.recording import RecordingClient
from mbench.evaluation.conditions import Condition
from mbench.evaluation.evaluation_config import (
    EvaluationConfig,
    SubjectSettings,
)
from mbench.evaluation.scoring import Score, score
from mbench.evaluation.subject_texts import SubjectTexts
from mbench.evaluation.subjects import (
    LongContextSubject,
    Subject,
    answer_response_schema,
)
from mbench.pass_run import BatchRefusedError, refusing, run_items
from mbench.startup import Benchmark
from mbench.task import BatchParameters, TaskPlace
from mbench.written_form import FormError, Json, read_form, written_form

_RUN_FILE = "run.json"
# A file is written under its name with this suffix and then renamed, so a
# file under its own name is whole.
_TEMPORARY = ".tmp"


class AnswerFileError(ValueError):
    """An answer file that can't be read as one; names the file."""


@dataclass(frozen=True)
class AnswerRecord:
    """One Subject's answer to one task under one condition, as scored."""

    condition: Condition
    # The output text as it came, with the served model, the provider and
    # the reported usage, written at the record's level.
    response: LlmResponse = field(metadata={"inline": True})
    # Whether a response schema constrained the call's decoding.
    constrained: bool
    # As scored when the record was written: a scorer fix rewrites the file.
    score: Score


def answer_file_text(records: Sequence[AnswerRecord]) -> str:
    """The answer file: one line per record, the five in condition order."""

    conditions = [record.condition for record in records]
    if conditions != list(Condition):
        raise ValueError(
            "an answer file holds the five conditions in order, not "
            f"{[condition.value for condition in conditions]}"
        )

    return "".join(
        json.dumps(written_form(record), ensure_ascii=False, allow_nan=False)
        + "\n"
        for record in records
    )


def read_answer_file(path: Path) -> tuple[AnswerRecord, ...]:
    """The answer file's five records, in condition order."""

    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise AnswerFileError(f"{path}: {error}") from error

    # Split at newlines alone: JSON leaves some characters unescaped that
    # `splitlines` would break an output's text at, such as U+2028.
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    records = tuple(
        _record(path, f"line {number}", line)
        for number, line in enumerate(lines, start=1)
    )

    if len(records) != len(Condition):
        raise AnswerFileError(
            f"{path}: holds {len(records)} records, not {len(Condition)}"
        )
    for number, (record, condition) in enumerate(
        zip(records, Condition, strict=True), start=1
    ):
        if record.condition is not condition:
            raise AnswerFileError(
                f"{path}: line {number} is {record.condition.value}, "
                f"not {condition.value}"
            )

    return records


def _record(path: Path, at: str, line: str) -> AnswerRecord:
    """The record one line of the file holds."""

    try:
        form = cast(Json, json.loads(line))
    except json.JSONDecodeError as error:
        raise AnswerFileError(f"{path}: {at} is not JSON: {error}") from error

    # A record holds no value of a pack's, so no table is needed to read it.
    try:
        return read_form(form, AnswerRecord)
    except FormError as error:
        raise AnswerFileError(f"{path}: {at} {error}") from error


@dataclass(frozen=True)
class Unit:
    """One task answered by one Subject: an answer file's worth of work."""

    place: TaskPlace
    # The Subject's name in the evaluation config.
    subject: str


@dataclass(frozen=True)
class EvaluationSummary:
    """What an evaluation run did."""

    # In batch order, and within a task in the config's Subject order.
    answered: tuple[Unit, ...]


def evaluate_batch(
    benchmark: Benchmark,
    config: EvaluationConfig,
    texts: SubjectTexts,
    batch: Path,
    run: Path,
    client: RecordingClient,
) -> EvaluationSummary:
    """Have each Subject answer each of the batch's tasks into the run."""

    # A published batch holds no Subject's answers, so a run inside it is
    # refused before anything is written or called.
    if run.resolve().is_relative_to(batch.resolve()):
        raise BatchRefusedError(
            f"{run}: is inside the batch {batch}; put the run beside it"
        )

    with refusing(batch):
        found = batch_file(batch)
        if found is None:
            raise BatchRefusedError(f"{batch}: holds no batch")
        parameters = found.parameters

    # Before any unit starts, so a run that can't write it is refused.
    with refusing(run):
        _write_run_file(run, parameters)

    # Each task's seed, which names the cassettes its units answer on.
    seeds = {place: task.task_seed for place, task in parameters.tasks()}
    units = [
        Unit(place, subject.name)
        for place in seeds
        for subject in config.subjects
    ]
    subjects = {subject.name: subject for subject in config.subjects}

    # The answer file is the unit's done mark, written whole by its job, so
    # there is nothing left to mark once the job returns.
    job = partial(
        _answer, benchmark, texts, batch, run, client, seeds, subjects
    )
    result = run_items(
        units,
        lambda unit: _answer_path(run, unit).is_file(),
        lambda unit: None,
        job,
        None,
        _unit_name,
    )

    return EvaluationSummary(answered=tuple(unit for unit, _ in result.done))


def _write_run_file(run: Path, parameters: BatchParameters) -> None:
    """Write which batch the run answers, unless an earlier run did."""

    path = run / _RUN_FILE
    if not path.exists():
        form = written_form(parameters)
        _write_whole(
            path, json.dumps(form, indent=2, ensure_ascii=False) + "\n"
        )


def _answer(
    benchmark: Benchmark,
    texts: SubjectTexts,
    batch: Path,
    run: Path,
    client: RecordingClient,
    seeds: dict[TaskPlace, int],
    subjects: dict[str, SubjectSettings],
    unit: Unit,
) -> None:
    """Have the unit's Subject answer its task, and write its answer file."""

    place = unit.place
    settings = subjects[unit.subject]

    # Read by place, so the run rebuilds no task.
    key = read_evaluation_key(benchmark, batch, place)
    question = read_question(batch, place)
    graph = read_graph_twin(batch, place)
    dialogue = read_dialogue_twin(batch, place)
    schema = answer_response_schema(benchmark.pack, question.asked)

    records = []
    label = cassette_label(seeds[place], settings)
    with client.cassette(label) as cassette:
        subject: Subject = LongContextSubject(settings, cassette)
        for condition in Condition:
            material = condition.material(
                texts, graph, dialogue, key.oracle_sessions
            )
            reading = subject.open_reading(material.preface)
            for session in material.sessions:
                reading.ingest(session)
            response = reading.answer(
                question.question, texts.answer_instruction, schema
            )
            records.append(
                AnswerRecord(
                    condition=condition,
                    response=response,
                    # Every call is sent under the answer's schema.
                    constrained=True,
                    score=score(response.text, key, benchmark.pack),
                )
            )

    _write_whole(_answer_path(run, unit), answer_file_text(records))


def cassette_label(task_seed: int, subject: SubjectSettings) -> str:
    """The label of the cassette a Subject answers the task of that seed on."""

    # One per task and Subject, so no two units share a recording and a
    # Subject added later shares none with those before it.
    return f"{task_seed}/evaluate/{subject.name}"


def _answer_path(run: Path, unit: Unit) -> Path:
    """Where the run saves the unit's answer file."""

    place = unit.place
    cell, index = cell_name(place.cell), str(place.index)

    return run / "answers" / cell / index / f"{unit.subject}.jsonl"


def _unit_name(unit: Unit) -> str:
    """The unit as a message names it: its task and its Subject."""

    return f"{place_name(unit.place)} subject {unit.subject}"


def _write_whole(path: Path, text: str) -> None:
    """Write the text to the path, which never holds only part of it."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + _TEMPORARY)
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)
