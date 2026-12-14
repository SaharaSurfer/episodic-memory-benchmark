import re
import tomllib
from collections import Counter
from collections.abc import Mapping, Set
from dataclasses import dataclass
from enum import StrEnum, auto
from pathlib import Path
from typing import Any

COMMITTED_EVALUATION_CONFIG = (
    Path(__file__).resolve().parents[2] / "evaluation.toml"
)

# A name goes into file names and cassette labels, so it can't be `.` or
# `..` or hold a separator.
_SLUG = re.compile(r"[a-z0-9][a-z0-9.-]*")


class BadEvaluationConfig(ValueError):
    """An evaluation config breaks a rule; names the field at fault."""

    def __init__(self, field: str, problem: str) -> None:
        """Hold the dotted name of the field, and state it with the problem."""

        self.field = field
        super().__init__(f"{field}: {problem}")


class CallPath(StrEnum):
    """How a Subject's answers are obtained: call by call, or in a batch."""

    SYNC = auto()
    BATCH = auto()


@dataclass(frozen=True)
class SubjectSettings:
    """One Subject: the name it goes by, and the model and endpoint it is."""

    # Names the Subject's answer files and cassettes.
    name: str
    model: str
    # The one provider every call is served by, never a fallback.
    provider: str
    path: CallPath

    def __post_init__(self) -> None:
        """Refuse a name that is no slug, and a blank model or provider."""

        _check_name(self.name)

        for field, text in (("model", self.model), ("provider", self.provider)):
            if not text.strip():
                raise BadEvaluationConfig(
                    f"subjects.{self.name}.{field}", "needs some text"
                )


@dataclass(frozen=True)
class EvaluationConfig:
    """The Subjects a batch is evaluated on, in the order they are listed."""

    subjects: tuple[SubjectSettings, ...]

    def __post_init__(self) -> None:
        """Refuse an empty list, and two Subjects with one name."""

        if not self.subjects:
            raise BadEvaluationConfig("subjects", "needs one or more Subjects")

        # Two Subjects of one name would write one answer file twice.
        counts = Counter(subject.name for subject in self.subjects)
        for name, count in counts.items():
            if count > 1:
                raise BadEvaluationConfig(
                    "subjects.name", f"{name!r} names two Subjects"
                )


def load_evaluation_config(
    path: Path = COMMITTED_EVALUATION_CONFIG,
) -> EvaluationConfig:
    """The evaluation config in the TOML file at the path."""

    return parse_evaluation_config(path.read_text(encoding="utf-8"))


def parse_evaluation_config(text: str) -> EvaluationConfig:
    """The evaluation config a TOML text states, checked."""

    document = tomllib.loads(text)
    _only_known(document, "", {"subjects"})

    tables = _value(document, "subjects")
    if not isinstance(tables, list) or not all(
        isinstance(table, dict) for table in tables
    ):
        raise BadEvaluationConfig("subjects", "must be a list of tables")

    return EvaluationConfig(subjects=tuple(map(_subject, tables)))


def _subject(table: Mapping[str, Any]) -> SubjectSettings:
    """The Subject one table of the list states, checked."""

    # The name comes first, so every other field's error can name its Subject.
    name = _text(table, "subjects.name")
    _check_name(name)
    prefix = f"subjects.{name}."
    _only_known(table, prefix, {"name", "model", "provider", "path"})

    model = _text(table, f"{prefix}model")
    provider = _text(table, f"{prefix}provider")
    path = _text(table, f"{prefix}path")

    try:
        call_path = CallPath(path)
    except ValueError:
        raise BadEvaluationConfig(
            f"{prefix}path", f"unknown path {path!r}"
        ) from None

    return SubjectSettings(
        name=name, model=model, provider=provider, path=call_path
    )


def _check_name(name: str) -> None:
    """Refuse a Subject's name that is no slug."""

    if not _SLUG.fullmatch(name):
        raise BadEvaluationConfig(
            "subjects.name",
            f"{name!r} needs lowercase letters, digits, dots and hyphens,"
            " starting with a letter or digit",
        )


def _only_known(table: Mapping[str, Any], prefix: str, known: Set[str]) -> None:
    """Refuse the first field the table holds that the config has no use for."""

    strays = sorted(table.keys() - known)
    if strays:
        raise BadEvaluationConfig(f"{prefix}{strays[0]}", "unknown field")


def _value(table: Mapping[str, Any], field: str) -> Any:
    """The value the dotted field names in its table, refused if missing."""

    # The key is the field's last part: a name's dots come before it.
    name = field.rpartition(".")[2]
    if name not in table:
        raise BadEvaluationConfig(field, "missing")

    return table[name]


def _text(table: Mapping[str, Any], field: str) -> str:
    """A string field."""

    value = _value(table, field)
    if not isinstance(value, str):
        raise BadEvaluationConfig(field, "must be a string")

    return value
