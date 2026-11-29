import datetime
from dataclasses import dataclass
from enum import StrEnum, auto
from random import Random

from mbench.core.records.log import Log


class CueForm(StrEnum):
    """How a dated cue names the session of the version asked."""

    # The session's date: "on 4 August 2022".
    EXACT = auto()


@dataclass(frozen=True)
class DatedCue:
    """A time the question gives, naming exactly one session, by its form.

    It holds what the form says and never the session's index, which
    evidence holds.
    """

    form: CueForm
    date: datetime.date


def cue_forms(log: Log, session: int) -> tuple[DatedCue, ...]:
    """Every form that picks out the session and no other of the dated log."""

    date = log.sessions[session].date
    if date is None:
        raise ValueError(f"session {session} of the log is not dated")

    # Another session on the date would make it name two.
    shared = any(
        row.date == date
        for index, row in log.sessions.items()
        if index != session
    )
    if shared:
        return ()

    return (DatedCue(CueForm.EXACT, date),)


def drawn_cue(log: Log, session: int, stream: Random) -> DatedCue | None:
    """One of the forms that pick out the session; None if none does."""

    forms = cue_forms(log, session)
    if not forms:
        return None

    return stream.choice(forms)
