import json
import re
from collections.abc import Set
from dataclasses import dataclass

from mbench.packs.spec import LoadedPack
from mbench.rendering.broker import RenderingFailure
from mbench.rendering.broker_view import SessionView
from mbench.rendering.planner import PlannedTurn, TurnKind


@dataclass(frozen=True)
class AcceptedTurn:
    """A reply that passed the per-turn checks, as the session keeps it."""

    speaker: str
    # Stripped of surrounding whitespace, nothing else.
    text: str
    # The labels the reply cited, repeats removed, in their first order.
    cited: tuple[str, ...]


@dataclass(frozen=True)
class Rejection:
    """Why a reply failed the per-turn checks, and what failed."""

    reason: RenderingFailure
    # The labels, or the missing forms, the reason is about; empty when it
    # is about the reply as a whole.
    detail: tuple[str, ...]


def check_turn(
    reply: str,
    turn: PlannedTurn,
    session: SessionView,
    named: Set[str],
    pack: LoadedPack,
) -> AcceptedTurn | Rejection:
    """The reply as the planned turn, or the first check it fails."""

    # `named` holds the handles of the entities earlier turns of the session
    # have named.
    accepted = _read_turn(reply, turn.speaker, pack)
    if accepted is None:
        return Rejection(RenderingFailure.MALFORMED_TURN, ())

    # A raise carries its topic's labels but states none of them, so only a
    # state has labels it may, and must, cite.
    to_state = turn.labels if turn.kind is TurnKind.STATE else ()
    rejection = _stray_citation(accepted.cited, to_state, session)
    if rejection is not None:
        return rejection

    unsaid = tuple(label for label in to_state if label not in accepted.cited)
    if unsaid:
        return Rejection(RenderingFailure.DISCLOSURE_UNSAID, unsaid)

    return accepted


def _read_turn(
    reply: str, speaker: str, pack: LoadedPack
) -> AcceptedTurn | None:
    """The reply as a turn of one line, or None if it isn't one."""

    try:
        parsed = json.loads(reply)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict) or parsed.keys() != {"text", "cited"}:
        return None
    text, cited = parsed["text"], parsed["cited"]
    if not isinstance(text, str) or not isinstance(cited, list):
        return None
    if not all(isinstance(label, str) for label in cited):
        return None

    text = text.strip()
    # Any line boundary splitlines knows, not just "\n", would split the
    # turn's line in the dialogue twin.
    if text.splitlines() != [text]:
        return None
    if _opens_with_speaker(pack).match(text):
        return None
    if not any(character.isalpha() for character in text):
        return None

    return AcceptedTurn(speaker, text, tuple(dict.fromkeys(cited)))


def _stray_citation(
    cited: tuple[str, ...], to_state: tuple[str, ...], session: SessionView
) -> Rejection | None:
    """Why a cited label isn't the turn's to cite, or None if all are."""

    session_labels = {disclosure.label for disclosure in session.disclosures}
    foreign = tuple(label for label in cited if label not in session_labels)
    if foreign:
        return Rejection(RenderingFailure.FOREIGN_CITATION, foreign)

    off_turn = tuple(label for label in cited if label not in to_state)
    if off_turn:
        return Rejection(RenderingFailure.DISCLOSURE_OFF_TURN, off_turn)

    return None


def _opens_with_speaker(pack: LoadedPack) -> re.Pattern[str]:
    """A speaker id and a colon at a text's start, as a twin line opens."""

    ids = "|".join(re.escape(speaker) for speaker in pack.speakers)

    return re.compile(rf"(?:{ids}) *:")
