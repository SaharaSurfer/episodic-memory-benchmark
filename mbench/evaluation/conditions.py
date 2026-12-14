from collections.abc import Collection
from dataclasses import dataclass
from enum import StrEnum, auto

from mbench.evaluation.subject_texts import SubjectTexts
from mbench.session_texts import SessionTexts


class Format(StrEnum):
    """Which twin a condition shows."""

    GRAPH = auto()
    DIALOGUE = auto()


class Scope(StrEnum):
    """How much of the history a condition shows."""

    FULL = auto()
    ORACLE = auto()


@dataclass(frozen=True)
class Preface:
    """The text put before a twin's sessions, and how those sessions part."""

    # The format note or the intro.
    text: str

    # What stands between two sessions' texts. The twin sets it as it sets
    # the text, so a reader handed the preface needs nothing else to lay the
    # sessions out.
    separator: str


@dataclass(frozen=True)
class Material:
    """What a Subject reads under a condition, besides the question."""

    # None under closed book.
    preface: Preface | None

    # The sessions' texts, in index order.
    sessions: tuple[str, ...]

    def __post_init__(self) -> None:
        """Refuse sessions with no preface, which no message could lay out."""

        if self.preface is None and self.sessions:
            raise ValueError("sessions need a preface to be laid out")


class Condition(StrEnum):
    """One of the five ways a task is asked, in the order they are asked."""

    # Valued by its name, so an answer record says which condition it is.
    # Its format is `twin_format`, since a string's `format` is a method.
    twin_format: Format | None
    scope: Scope | None

    # Closed book first and the full contexts last, so a unit that fails for
    # size or balance fails before its dearest call.
    CLOSED_BOOK = (auto(), None, None)
    GRAPH_ORACLE = (auto(), Format.GRAPH, Scope.ORACLE)
    DIALOGUE_ORACLE = (auto(), Format.DIALOGUE, Scope.ORACLE)
    GRAPH_FULL = (auto(), Format.GRAPH, Scope.FULL)
    DIALOGUE_FULL = (auto(), Format.DIALOGUE, Scope.FULL)

    def __new__(
        cls, name: str, twin_format: Format | None, scope: Scope | None
    ) -> "Condition":
        """The member valued by its name, keeping its format and scope."""

        member = str.__new__(cls, name)
        member._value_ = name
        member.twin_format = twin_format
        member.scope = scope

        return member

    def material(
        self,
        subject_texts: SubjectTexts,
        graph: SessionTexts,
        dialogue: SessionTexts,
        oracle: Collection[int],
    ) -> Material:
        """The preface and the session texts this condition shows a Subject."""

        if self.twin_format is None:
            return Material(preface=None, sessions=())

        # A graph block is one line, so a newline parts two; a dialogue
        # session runs over many lines, so a blank line marks where one ends.
        if self.twin_format is Format.GRAPH:
            preface, twin = Preface(subject_texts.format_note, "\n"), graph
        else:
            preface, twin = Preface(subject_texts.intro, "\n\n"), dialogue

        if self.scope is Scope.FULL:
            return Material(preface=preface, sessions=twin.texts)

        # The oracle set comes as indices, so nothing here reads the evaluation
        # key.
        return Material(preface=preface, sessions=twin.texts_for(oracle))


def user_message(
    material: Material, question: str, answer_instruction: str
) -> str:
    """The one user message a Subject is sent: its material, then the ask."""

    ask = [question, answer_instruction]

    # Closed book: the material holds no sessions either.
    preface = material.preface
    if preface is None:
        return "\n\n".join(ask)

    history = preface.separator.join(material.sessions)

    return "\n\n".join([preface.text, history, *ask])
