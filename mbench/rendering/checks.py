import json
import re
from collections.abc import Sequence, Set
from dataclasses import dataclass
from pathlib import Path

from mbench.packs.spec import LoadedPack
from mbench.rendering.broker import RenderingFailure, SoftFailure
from mbench.rendering.broker_view import DisclosureView, EntityView, SessionView
from mbench.rendering.planner import PlannedTurn, TurnKind

# One phrase per line, each matched case-insensitively from the start of a
# word: "confirm" also flags "confirmed".
HEDGES = Path(__file__).with_name("hedges.txt")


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
    # The labels, the missing forms or the stray numbers the reason is
    # about; empty when it is about the reply as a whole.
    detail: tuple[str, ...]
    # Whether the detail holds runs of digits outside every form the turn
    # may say, rather than forms missing from it.
    stray_numbers: bool = False


@dataclass(frozen=True)
class SoftRejection:
    """Why an accepted turn reads badly, and what reads so."""

    reason: SoftFailure
    # The speaker's earlier openings, or the hedge as the turn writes it;
    # empty for a question.
    detail: tuple[str, ...]


def check_turn(
    reply: str,
    turn: PlannedTurn,
    session: SessionView,
    named: Set[str],
    stated: Set[str],
    pack: LoadedPack,
) -> AcceptedTurn | Rejection:
    """The reply as the planned turn, or the first check it fails."""

    # `named` holds the handles of the entities earlier turns of the session
    # have named, and `stated` the labels they cited.
    accepted = _read_turn(reply, turn.speaker, pack)
    if accepted is None:
        return Rejection(RenderingFailure.MALFORMED_TURN, ())

    # A raise carries its topic's labels but states none of them, so only a
    # state has labels it may, and must, cite.
    to_state = turn.labels if turn.kind is TurnKind.STATE else ()
    rejection = _stray_citation(accepted.cited, to_state, session)
    if rejection is not None:
        return rejection

    missing = _missing_forms(accepted, turn, session, named)
    if missing:
        return Rejection(RenderingFailure.VALUE_NOT_VERBATIM, missing)

    stray = _stray_numbers(accepted.text, {*turn.labels, *stated}, session)
    if stray:
        return Rejection(
            RenderingFailure.VALUE_NOT_VERBATIM, stray, stray_numbers=True
        )

    unsaid = tuple(label for label in to_state if label not in accepted.cited)
    if unsaid:
        return Rejection(RenderingFailure.DISCLOSURE_UNSAID, unsaid)

    return accepted


def named_after(
    accepted: AcceptedTurn,
    turn: PlannedTurn,
    session: SessionView,
    named: Set[str],
) -> frozenset[str]:
    """The handles of the entities named once the accepted turn is said."""

    by_label = _by_label(session)
    targets = {
        target.handle
        for label in accepted.cited
        if (target := by_label[label].target) is not None
    }

    return frozenset(named) | _about(turn, session).keys() | targets


def soft_check(
    accepted: AcceptedTurn, kind: TurnKind, earlier: Sequence[AcceptedTurn]
) -> SoftRejection | None:
    """The first soft check the accepted turn fails, or None."""

    # `earlier` holds the session's turns accepted before this one.
    openings = tuple(
        dict.fromkeys(
            _opening(turn.text)
            for turn in earlier
            if turn.speaker == accepted.speaker
        )
    )

    if _opening(accepted.text) in openings:
        return SoftRejection(SoftFailure.OPENING_REPEATED, openings)

    if kind is not TurnKind.STATE:
        return None
    if "?" in accepted.text:
        return SoftRejection(SoftFailure.FACT_ASKED, ())
    hedge = _HEDGE.search(accepted.text)
    if hedge is not None:
        return SoftRejection(SoftFailure.FACT_HEDGED, (hedge.group(),))

    return None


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


def _missing_forms(
    accepted: AcceptedTurn,
    turn: PlannedTurn,
    session: SessionView,
    named: Set[str],
) -> tuple[str, ...]:
    """The forms the turn must contain verbatim but doesn't, in order."""

    by_label = _by_label(session)
    forms = [
        form for label in accepted.cited for form in _forms(by_label[label])
    ]
    # An entity's first naming in the session is by its anchor, cited or not,
    # so a later turn can refer to it briefly.
    for handle, entity in _about(turn, session).items():
        if handle not in named:
            forms.extend(entity.anchor_parts)

    return tuple(
        form for form in dict.fromkeys(forms) if not _has(accepted.text, form)
    )


def _stray_numbers(
    text: str, labels: Set[str], session: SessionView
) -> tuple[str, ...]:
    """The text's runs of digits outside every form the labels may say."""

    by_label = _by_label(session)
    covered = [
        span
        for label in labels
        for form in _sayable(by_label[label])
        for span in _spans(text, form)
    ]

    # A number spelled out in words has no digits, so it is not checked.
    runs = (
        run.group()
        for run in re.finditer(r"\d+", text)
        if not any(
            start <= run.start() and run.end() <= end for start, end in covered
        )
    )

    return tuple(dict.fromkeys(runs))


def _sayable(disclosure: DisclosureView) -> tuple[str, ...]:
    """The forms a turn may say for the disclosure: its value and anchors."""

    target = disclosure.target
    said = () if disclosure.said is None else (disclosure.said,)
    targets = () if target is None else target.anchor_parts

    return (*said, *disclosure.entity.anchor_parts, *targets)


def _forms(disclosure: DisclosureView) -> tuple[str, ...]:
    """What a turn citing the disclosure must contain verbatim."""

    if disclosure.target is not None:
        return disclosure.target.anchor_parts
    # Only a link's said form is None, and a link has a target.
    assert disclosure.said is not None

    return (disclosure.said,)


def _about(turn: PlannedTurn, session: SessionView) -> dict[str, EntityView]:
    """The entities a raise or state is about, by handle, in label order."""

    if turn.kind not in (TurnKind.RAISE, TurnKind.STATE):
        return {}
    by_label = _by_label(session)

    return {
        by_label[label].entity.handle: by_label[label].entity
        for label in turn.labels
    }


def _by_label(session: SessionView) -> dict[str, DisclosureView]:
    """The session's disclosures by their labels."""

    return {disclosure.label: disclosure for disclosure in session.disclosures}


def _has(text: str, form: str) -> bool:
    """Whether the text holds the form, its first letter's case aside."""

    return any(variant in text for variant in _variants(form))


def _spans(text: str, form: str) -> list[tuple[int, int]]:
    """Where the text holds the form, its first letter's case aside."""

    spans: list[tuple[int, int]] = []
    for variant in _variants(form):
        # A lookahead finds overlapping occurrences too: a run of digits
        # may lie only inside the later of two.
        spans.extend(
            (found.start(), found.start() + len(variant))
            for found in re.finditer(f"(?={re.escape(variant)})", text)
        )

    return spans


def _variants(form: str) -> set[str]:
    """The form as written and with its first letter's case swapped."""

    return {form, form[:1].swapcase() + form[1:]}


def _opens_with_speaker(pack: LoadedPack) -> re.Pattern[str]:
    """A speaker id and a colon at a text's start, as a twin line opens."""

    ids = "|".join(re.escape(speaker) for speaker in pack.speakers)

    return re.compile(rf"(?:{ids}) *:")


def _opening(text: str) -> str:
    """The text's first three words, lower-cased, letters and apostrophes."""

    return " ".join(re.findall(r"[a-z']+", text.lower())[:3])


def _hedge_pattern(path: Path) -> re.Pattern[str]:
    """Any phrase of the hedge list, case aside, from a word's start."""

    phrases = [
        line.strip() for line in path.read_text(encoding="utf-8").splitlines()
    ]
    alternatives = "|".join(re.escape(phrase) for phrase in phrases if phrase)

    return re.compile(rf"\b(?:{alternatives})", re.IGNORECASE)


_HEDGE = _hedge_pattern(HEDGES)
