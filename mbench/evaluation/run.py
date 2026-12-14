import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from mbench.core.llm_client.client import LlmResponse
from mbench.evaluation.conditions import Condition
from mbench.evaluation.scoring import Score
from mbench.written_form import FormError, Json, read_form, written_form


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
