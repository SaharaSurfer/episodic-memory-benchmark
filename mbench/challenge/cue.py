import datetime
from dataclasses import dataclass
from enum import StrEnum, auto
from random import Random

from mbench.config import CueWeights
from mbench.core.records.log import Log


class CueForm(StrEnum):
    """How a dated cue names the session of the version asked."""

    # The session's month and year: "in the conversation in August 2022".
    COARSE = auto()
    # The session's date: "on 4 August 2022".
    EXACT = auto()


@dataclass(frozen=True)
class DatedCue:
    """A time the question gives, naming exactly one session, by its form.

    It holds what the form says and never the session's index, which
    evidence holds.
    """

    form: CueForm
    # The session's date; the form says how much of it the question gives.
    date: datetime.date

    def fits(self, date: datetime.date) -> bool:
        """Whether a session on the date is one the cue's words could name."""

        match self.form:
            case CueForm.COARSE:
                return (date.year, date.month) == (
                    self.date.year,
                    self.date.month,
                )
            case CueForm.EXACT:
                return date == self.date


def cue_forms(log: Log, session: int) -> tuple[DatedCue, ...]:
    """Every form that picks out the session and no other of the dated log."""

    date = log.sessions[session].date
    if date is None:
        raise ValueError(f"session {session} of the log is not dated")

    others = [
        row.date for index, row in log.sessions.items() if index != session
    ]
    cues = (DatedCue(form, date) for form in CueForm)

    # Another session the words fit would make the cue name two.
    return tuple(
        cue
        for cue in cues
        if not any(other is not None and cue.fits(other) for other in others)
    )


def drawn_cue(
    cues: tuple[DatedCue, ...], weights: CueWeights, stream: Random
) -> DatedCue | None:
    """One of the cues, drawn by its form's weight; None if there is none."""

    if not cues:
        return None

    # Forms that all weigh nothing are drawn alike: a weight ranks the
    # forms, and never leaves a session no form names it by.
    weight_of = {cue: _weight(cue.form, weights) for cue in cues}
    if not any(weight_of.values()):
        weight_of = dict.fromkeys(cues, 1.0)

    # Drawn whatever the cues are, so the stream's use doesn't hang on them.
    roll = stream.random()

    # The exact date's chance is its weight's share, raised to the exact
    # share where that is short of it, so the weights hold wherever they
    # already give the exact date its share.
    exact = next((cue for cue in cues if cue.form is CueForm.EXACT), None)
    if exact is not None:
        chance = max(
            weights.exact_share, weight_of[exact] / sum(weight_of.values())
        )
        if roll < chance:
            return exact
        del weight_of[exact]

    # Left with no weight only when the exact date's chance was all of it.
    (drawn,) = stream.choices(list(weight_of), list(weight_of.values()))
    return drawn


def _weight(form: CueForm, weights: CueWeights) -> float:
    """The form's weight in the draw."""

    match form:
        case CueForm.COARSE:
            return weights.coarse
        case CueForm.EXACT:
            return weights.exact
