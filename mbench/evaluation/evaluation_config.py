import math
import re
import tomllib
from collections import Counter
from collections.abc import Mapping, Set
from dataclasses import dataclass
from enum import StrEnum, auto
from pathlib import Path
from typing import Any

from mbench.core.llm_client.client import (
    SAMPLING_NAMES,
    SamplingValue,
    sampling_problem,
)
from mbench.core.records.frozen import freeze

COMMITTED_EVALUATION_CONFIG = (
    Path(__file__).resolve().parents[2] / "evaluation.toml"
)

# A name goes into file names and cassette labels, so it can't be `.` or
# `..` or hold a separator.
_SLUG = re.compile(r"[a-z0-9][a-z0-9.-]*")

# Sampling names the client could send but a Subject is never sent, each
# with why.
_NEVER_SENT = {
    "reasoning_effort": "its reasoning effort is never set",
    # A cap would be a value the card leaves unsaid.
    "max_tokens": "no output cap is sent",
    "max_completion_tokens": "no output cap is sent",
}

_SUBJECT_SAMPLING_NAMES = sorted(SAMPLING_NAMES - _NEVER_SENT.keys())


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
    """One Subject: its name, the model and endpoint, and what it is sent."""

    # Names the Subject's answer files and cassettes.
    name: str
    model: str
    # The one provider every call is served by, never a fallback.
    provider: str
    # The model card's sampling values, recorded beside what is sent so a
    # reader sees that the card won; never sent as such. Read-only once built.
    card: Mapping[str, SamplingValue]
    # The values each request carries, by the provider's names for them;
    # none sends nothing. Read-only once built.
    sampling: Mapping[str, SamplingValue]
    path: CallPath
    # The largest request the Subject is sent: the UTF-8 size of the one user
    # message, checked before any call is paid for.
    request_bytes: int
    # Dollars per million tokens at the pinned provider.
    input_price: float
    output_price: float

    def __post_init__(self) -> None:
        """Refuse a bad name, a blank text, and a value of the wrong form."""

        _check_name(self.name)
        prefix = f"subjects.{self.name}."

        for field, text in (("model", self.model), ("provider", self.provider)):
            if not text.strip():
                raise BadEvaluationConfig(f"{prefix}{field}", "needs some text")

        for name, value in self.card.items():
            problem = _card_problem(value)
            if problem is not None:
                raise BadEvaluationConfig(f"{prefix}card.{name}", problem)

        # Here, not at the first call, so a typo fails at load, replay too.
        for name, value in self.sampling.items():
            problem = _subject_sampling_problem(name, value)
            if problem is not None:
                raise BadEvaluationConfig(f"{prefix}sampling.{name}", problem)

        for field, value, problem_of in (
            ("request_bytes", self.request_bytes, _request_bytes_problem),
            ("input_price", self.input_price, _price_problem),
            ("output_price", self.output_price, _price_problem),
        ):
            problem = problem_of(value)
            if problem is not None:
                raise BadEvaluationConfig(f"{prefix}{field}", problem)

        # Copies, so the caller's dicts can't change what the config says.
        object.__setattr__(self, "card", freeze(self.card))
        object.__setattr__(self, "sampling", freeze(self.sampling))

    def __hash__(self) -> int:
        """A hash over the values, as a read-only view of a dict has none."""

        return hash(
            (
                self.name,
                self.model,
                self.provider,
                frozenset(self.card.items()),
                frozenset(self.sampling.items()),
                self.path,
                self.request_bytes,
                self.input_price,
                self.output_price,
            )
        )

    def __reduce__(self) -> tuple[object, ...]:
        """Rebuild from plain dicts, as a read-only view can't be pickled."""

        # Worker processes are handed the config, so it crosses a pickle.
        return (
            SubjectSettings,
            (
                self.name,
                self.model,
                self.provider,
                dict(self.card),
                dict(self.sampling),
                self.path,
                self.request_bytes,
                self.input_price,
                self.output_price,
            ),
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
    _only_known(
        table,
        prefix,
        {
            "name",
            "model",
            "provider",
            "card",
            "sampling",
            "path",
            "request_bytes",
            "input_price",
            "output_price",
        },
    )

    model = _text(table, f"{prefix}model")
    provider = _text(table, f"{prefix}provider")
    card = _table(table, f"{prefix}card")
    sampling = _table(table, f"{prefix}sampling")
    path = _text(table, f"{prefix}path")

    try:
        call_path = CallPath(path)
    except ValueError:
        raise BadEvaluationConfig(
            f"{prefix}path", f"unknown path {path!r}"
        ) from None

    return SubjectSettings(
        name=name,
        model=model,
        provider=provider,
        card=card,
        sampling=sampling,
        path=call_path,
        # Their forms are checked by the Subject, with the other values.
        request_bytes=_value(table, f"{prefix}request_bytes"),
        input_price=_value(table, f"{prefix}input_price"),
        output_price=_value(table, f"{prefix}output_price"),
    )


def _card_problem(value: object) -> str | None:
    """What is wrong with recording the value in a card, if anything."""

    # A list or a table would leave the config unhashable, a NaN unequal to
    # itself, and a boolean equal to 1.
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return "must be a string or a number"
    if isinstance(value, float) and not math.isfinite(value):
        return "needs a finite number"

    return None


def _request_bytes_problem(value: object) -> str | None:
    """What is wrong with the value as a request limit, if anything."""

    # A boolean is an int to Python, and a TOML `1.0` is no whole number.
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return "needs a positive whole number"

    return None


def _price_problem(value: object) -> str | None:
    """What is wrong with the value as a price, if anything."""

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        return (
            "needs a finite number of dollars per million tokens, zero or more"
        )

    return None


def _subject_sampling_problem(name: str, value: object) -> str | None:
    """What is wrong with sending a Subject the value under the name, if any."""

    never = _NEVER_SENT.get(name)
    if never is not None:
        return f"is never sent to a Subject: {never}"

    # The client's own refusal would list the names a Subject is never sent.
    if name not in SAMPLING_NAMES:
        names = ", ".join(_SUBJECT_SAMPLING_NAMES)
        return f"is not a sampling setting a Subject is sent; one of {names}"

    return sampling_problem(name, value)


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


def _table(table: Mapping[str, Any], field: str) -> Mapping[str, Any]:
    """A field holding a table, its values checked by whoever reads it."""

    value = _value(table, field)
    if not isinstance(value, dict):
        raise BadEvaluationConfig(field, "must be a table")

    return value


def _text(table: Mapping[str, Any], field: str) -> str:
    """A string field."""

    value = _value(table, field)
    if not isinstance(value, str):
        raise BadEvaluationConfig(field, "must be a string")

    return value
