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
    # The disclosures it must state, by their labels in the session: its
    # riders first, then the rest.
    labels: tuple[str, ...]
    # Those of its labels that are riders, stated by naming their entity.
    riders: tuple[str, ...] = ()


def plan_session(
    session: SessionView, pack: LoadedPack, disclosures_per_turn: int
) -> tuple[PlannedTurn, ...]:
    """The session's turns, each stating one unit of its disclosures."""

    # A rider is said by naming its entity, so it rides with the entity's
    # first unit, outside the count, when the entity has more to state. The
    # unit's stater names the entity, whoever the rider's own source is.
    with_more = {
        disclosure.entity.handle
        for disclosure in session.disclosures
        if not disclosure.rider
    }

    units: list[list[DisclosureView]] = []
    # Riders held back for the first unit of their entity, by handle.
    held: dict[str, list[DisclosureView]] = {}
    # The one unit of each entity with nothing but riders, by handle.
    alone: dict[str, list[DisclosureView]] = {}
    for disclosure in session.disclosures:
        handle = disclosure.entity.handle
        if disclosure.rider and handle in with_more:
            held.setdefault(handle, []).append(disclosure)
        # A unit of riders alone is of an entity no other disclosure has, so
        # the topic below keeps every other disclosure out of it.
        elif disclosure.rider:
            if handle not in alone:
                alone[handle] = []
                units.append(alone[handle])
            alone[handle].append(disclosure)
        elif (
            units
            and _topic(units[-1][-1]) == _topic(disclosure)
            and len(units[-1]) < disclosures_per_turn
        ):
            units[-1].append(disclosure)
        else:
            units.append([disclosure])

    turns = []
    for unit in units:
        stating = held.pop(unit[0].entity.handle, []) + unit
        turns.append(
            PlannedTurn(
                speaker=_stater(unit[0], pack),
                kind=TurnKind.STATE,
                labels=tuple(disclosure.label for disclosure in stating),
                riders=tuple(
                    disclosure.label
                    for disclosure in stating
                    if disclosure.rider
                ),
            )
        )

    return tuple(turns)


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
