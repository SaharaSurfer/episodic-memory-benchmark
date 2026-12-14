from collections.abc import Collection
from dataclasses import dataclass
from enum import Enum, StrEnum, auto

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
class Material:
    """What a Subject reads under a condition, besides the question."""

    # The format note or the intro; none under closed book.
    preface: str | None

    # The sessions' texts, in index order.
    sessions: tuple[str, ...]


class Condition(Enum):
    """One of the five ways a task is asked, in the order they are asked."""

    # Closed book first and the full contexts last, so a unit that fails for
    # size or balance fails before its dearest call.
    CLOSED_BOOK = (None, None)
    GRAPH_ORACLE = (Format.GRAPH, Scope.ORACLE)
    DIALOGUE_ORACLE = (Format.DIALOGUE, Scope.ORACLE)
    GRAPH_FULL = (Format.GRAPH, Scope.FULL)
    DIALOGUE_FULL = (Format.DIALOGUE, Scope.FULL)

    def __init__(self, twin_format: Format | None, scope: Scope | None) -> None:
        """Keep the condition's format and scope by name."""

        self.format = twin_format
        self.scope = scope

    def material(
        self,
        subject_texts: SubjectTexts,
        graph: SessionTexts,
        dialogue: SessionTexts,
        oracle: Collection[int],
    ) -> Material:
        """The preface and the session texts this condition shows a Subject."""

        if self.format is None:
            return Material(preface=None, sessions=())

        if self.format is Format.GRAPH:
            preface, twin = subject_texts.format_note, graph
        else:
            preface, twin = subject_texts.intro, dialogue

        if self.scope is Scope.FULL:
            return Material(preface=preface, sessions=twin.texts)

        # The oracle set comes as indices, so nothing here reads the evaluation
        # key.
        return Material(preface=preface, sessions=twin.texts_for(oracle))
