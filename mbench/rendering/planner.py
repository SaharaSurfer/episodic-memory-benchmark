from dataclasses import dataclass
from enum import StrEnum, auto

from mbench.packs.spec import LoadedPack, SourceKind
from mbench.rendering.broker_view import DisclosureView, SessionView


class TurnKind(StrEnum):
    """What a planned turn does in the conversation."""

    # States its labels' disclosures.
    STATE = auto()


@dataclass(frozen=True)
class PlannedTurn:
    """One turn of a session, planned before any call."""

    # The id of the speaker who says it.
    speaker: str
    kind: TurnKind
    # The disclosures it must state, by their labels in the session.
    labels: tuple[str, ...]


def plan_session(
    session: SessionView, pack: LoadedPack, disclosures_per_turn: int
) -> tuple[PlannedTurn, ...]:
    """The session's turns, each stating one unit of its disclosures."""

    units: list[list[DisclosureView]] = []
    for disclosure in session.disclosures:
        if (
            units
            and _topic(units[-1][-1]) == _topic(disclosure)
            and len(units[-1]) < disclosures_per_turn
        ):
            units[-1].append(disclosure)
        else:
            units.append([disclosure])

    return tuple(
        PlannedTurn(
            speaker=_stater(unit[0], pack),
            kind=TurnKind.STATE,
            labels=tuple(disclosure.label for disclosure in unit),
        )
        for unit in units
    )


def _topic(disclosure: DisclosureView) -> tuple[str, str, str, str]:
    """What a unit shares: its entity, action type, initiator and source."""

    frame = disclosure.frame

    return (
        disclosure.entity.handle,
        frame.action_type,
        frame.initiator,
        frame.source,
    )


def _stater(disclosure: DisclosureView, pack: LoadedPack) -> str:
    """The speaker who states the disclosure's unit."""

    frame = disclosure.frame

    if frame.source_kind is SourceKind.SPEAKER:
        return frame.source

    # A document doesn't talk: the speaker for the actor it quotes reads it
    # out, the first declared if several represent that actor.
    for speaker in pack.speakers.values():
        if speaker.represents == frame.initiator:
            return speaker.id

    raise ValueError(f"no speaker represents {frame.initiator}")
