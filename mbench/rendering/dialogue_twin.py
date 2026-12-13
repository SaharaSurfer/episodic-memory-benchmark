import json
import re
from collections.abc import Iterable, Mapping, Sequence

from mbench.core.records.log import SessionRow
from mbench.core.values.rendering import said_date, session_label


def session_header(row: SessionRow) -> str:
    """A session's opening line: its label and date, as the graph twin has."""

    if row.date is None:
        raise ValueError(f"session {row.index} has no date")

    return f"{session_label(row.index)} · {said_date(row.date)}"


def session_text(turns: Iterable[tuple[str, str]]) -> str:
    """A session's accepted turns, one line each opened by its speaker's id."""

    return "\n".join(f"{speaker}: {text}" for speaker, text in turns)


def fits_a_line(text: str, speakers: Iterable[str]) -> bool:
    """Whether the text can stand as a turn's line, after its speaker's id."""

    # Any line boundary splitlines knows, not just "\n", would split the
    # turn's line.
    if text.splitlines() != [text]:
        return False

    # A speaker's id and a colon at the start would read as another turn.
    ids = "|".join(re.escape(speaker) for speaker in speakers)

    return re.match(rf"(?:{ids}) *:", text) is None


def dialogue_lines(
    sessions: Mapping[int, SessionRow], turns: Sequence[str]
) -> tuple[str, ...]:
    """Each session's line, in index order: its header and its turns."""

    if len(turns) != len(sessions):
        raise ValueError(
            f"{len(turns)} sessions rendered for a log of {len(sessions)}"
        )

    # A JSON string per line, so the turns' own newlines stay inside it.
    return tuple(
        json.dumps(
            f"{session_header(sessions[index])}\n{said}", ensure_ascii=False
        )
        + "\n"
        for index, said in zip(sorted(sessions), turns, strict=True)
    )
