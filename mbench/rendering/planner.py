import itertools
from collections import Counter
from dataclasses import dataclass, replace
from enum import StrEnum, auto
from typing import NoReturn

from mbench.core.records.log import READ
from mbench.packs.spec import Draw, LoadedPack, SourceKind
from mbench.rendering.broker_view import (
    DisclosureView,
    EntityView,
    SessionView,
)


class TurnKind(StrEnum):
    """What a planned turn does in the conversation."""

    # A speaker drawn per session greets and gives its persona's name.
    INTRO = auto()
    # Asks about its labels' disclosures, as its topic, stating none of them.
    RAISE = auto()
    # States its labels' disclosures.
    STATE = auto()
    # The owner's speaker notices that a conflict's two values differ.
    NOTICE = auto()
    # The other speaker can't say which of them applies.
    UNRESOLVED = auto()
    # Responds briefly to the other speaker, stating nothing.
    ACK = auto()
    # The speaker who started the conversation says why, stating nothing.
    PURPOSE = auto()
    # The speaker who started the conversation says it is done.
    DONE = auto()
    # The other speaker says goodbye.
    BYE = auto()


@dataclass(frozen=True)
class PlannedTurn:
    """One turn of a session, planned before any call."""

    # The id of the speaker who says it.
    speaker: str
    kind: TurnKind
    # The disclosures it must state, by their labels in the session: its
    # riders first, then the rest. A raise carries the labels and riders of
    # the turn it asks about, as its topic, and states none of them.
    labels: tuple[str, ...]
    # Those of its labels that are riders, stated by naming their entity (a
    # raise names none).
    riders: tuple[str, ...] = ()
    # What a conflict's acknowledgement is about: the relation's noun phrase
    # over the entity's mention. None for any other turn.
    about: str | None = None
    # The mention of the one entity the turn is about, when the last state,
    # or the raise just before, was about it too, so it may be referred to
    # briefly. None when it may not.
    brief: str | None = None
    # Whether a state brings up an entity nobody raised or was just talking
    # about, so it leads into it.
    lead: bool = False
    # Whether the turn is the starter's first after the intros, so it begins
    # by saying why the starter got in touch.
    purpose_first: bool = False


def plan_session(
    session: SessionView, pack: LoadedPack, disclosures_per_turn: int
) -> tuple[PlannedTurn, ...]:
    """The session's turns, alternating, framed by intros and a goodbye."""

    turns = _mark_brief(
        _plan_turns(session, pack, disclosures_per_turn), session
    )
    plan = _mark_lead(_mark_purpose(turns, pack), session)

    check_plan(plan, session)

    return plan


def check_plan(plan: tuple[PlannedTurn, ...], session: SessionView) -> None:
    """Raise unless each label is stated once, speakers alternate, done, bye."""

    # The planner's rules make every plan pass, so a failure is a bug in them,
    # never the LLM's: it is raised, not logged as a rendering failure.
    stated = Counter(
        label
        for turn in plan
        if turn.kind is TurnKind.STATE
        for label in turn.labels
    )
    for disclosure in session.disclosures:
        count = stated.pop(disclosure.label, 0)
        if count == 0:
            _raise_bug(session, f"{disclosure.label} is in no state turn")
        if count > 1:
            _raise_bug(session, f"{disclosure.label} is in {count} state turns")
    for label in stated:
        _raise_bug(session, f"{label} is stated but isn't the session's")

    for index, (before, after) in enumerate(itertools.pairwise(plan)):
        if before.speaker == after.speaker:
            _raise_bug(
                session,
                f"{after.speaker} has turns {index} and {index + 1} in a row",
            )

    ending = tuple(turn.kind for turn in plan[-2:])
    if ending != (TurnKind.DONE, TurnKind.BYE):
        _raise_bug(session, f"it ends {', '.join(ending)}, not done, bye")


def _raise_bug(session: SessionView, what: str) -> NoReturn:
    """Raise the planner's bug in the session's plan, naming what failed."""

    raise AssertionError(f"the plan of {session.label} is wrong: {what}")


def _plan_turns(
    session: SessionView, pack: LoadedPack, disclosures_per_turn: int
) -> tuple[PlannedTurn, ...]:
    """The session's turns, alternating, none marked brief."""

    # A rider is said by naming its entity, so it rides with the entity's
    # first unit, outside the count, when the entity has more to state. The
    # unit's stater names the entity, whoever the rider's own source is.
    with_more = {
        disclosure.entity.handle
        for disclosure in session.disclosures
        if not disclosure.rider
    }

    # A double disclosure is stated as one unit of both halves, at the place
    # of the first; it joins no other unit and none joins it.
    doubles = double_disclosures(session)
    # The units that are double disclosures.
    double_units: list[list[DisclosureView]] = []

    units: list[list[DisclosureView]] = []
    # Riders held back for the first unit of their entity, by handle.
    held: dict[str, list[DisclosureView]] = {}
    # The one unit of each entity with nothing but riders, by handle.
    alone: dict[str, list[DisclosureView]] = {}
    for disclosure in session.disclosures:
        handle = disclosure.entity.handle
        double = doubles.get(disclosure.label)
        if disclosure.rider and handle in with_more:
            held.setdefault(handle, []).append(disclosure)
        # A unit of riders alone is of an entity no other disclosure has, so
        # the topic below keeps every other disclosure out of it.
        elif disclosure.rider:
            if handle not in alone:
                alone[handle] = []
                units.append(alone[handle])
            alone[handle].append(disclosure)
        elif double is not None:
            if double[0] is disclosure:
                double_units.append(list(double))
                units.append(double_units[-1])
        elif (
            units
            and not any(units[-1] is unit for unit in double_units)
            and _topic(units[-1][-1]) == _topic(disclosure)
            and len(units[-1]) < disclosures_per_turn
        ):
            units[-1].append(disclosure)
        else:
            units.append([disclosure])

    # A persona drawn per session is new to the other speaker each time.
    turns = [
        PlannedTurn(speaker.id, TurnKind.INTRO, ())
        for speaker in pack.speakers.values()
        if speaker.draw is Draw.PER_SESSION
    ]
    # The entity and initiator of the unit before. A unit that shares them
    # follows on from it, so it isn't raised, even when that unit wasn't.
    acted_before: tuple[str, str] | None = None
    for unit in units:
        is_double = any(unit is double for double in double_units)
        stating = held.pop(unit[0].entity.handle, []) + unit
        state = PlannedTurn(
            speaker=_stater(unit, is_double, pack),
            kind=TurnKind.STATE,
            labels=tuple(disclosure.label for disclosure in stating),
            riders=tuple(
                disclosure.label for disclosure in stating if disclosure.rider
            ),
        )

        # Whoever acted brings the topic up when someone else states it, so
        # the frame's "who acted" is heard.
        initiator = unit[0].frame.initiator
        raiser = _speaker_of(initiator, pack)
        acted = (unit[0].entity.handle, initiator)
        if raiser != state.speaker and acted != acted_before:
            turns.append(replace(state, speaker=raiser, kind=TurnKind.RAISE))
        acted_before = acted
        turns.append(state)

        # Nobody can say which of a conflict's values applies, so the plan
        # says it was noticed and stays unresolved, never which is right.
        if is_double:
            first, second = unit
            if _value(first) != _value(second):
                turns.extend(_acknowledgement(first, pack))

    # The speaker who started the conversation ends it.
    starter = pack.started_by
    if starter is None:
        raise ValueError("the pack names no speaker who started the session")
    turns.append(PlannedTurn(starter, TurnKind.DONE, ()))
    turns.append(PlannedTurn(_other(starter, pack), TurnKind.BYE, ()))

    return _alternate(turns, pack)


def _alternate(
    turns: list[PlannedTurn], pack: LoadedPack
) -> tuple[PlannedTurn, ...]:
    """The turns, with the other speaker's between any two of one speaker."""

    alternating = turns[:1]
    for turn in turns[1:]:
        if turn.speaker == alternating[-1].speaker:
            listener = _other(turn.speaker, pack)
            # A speaker who asks brings up a topic it already knows the name
            # of; a rider would have the asker name the entity first, which
            # would make the asker its source.
            if (
                turn.kind is TurnKind.STATE
                and not turn.riders
                and pack.speakers[listener].asks
            ):
                alternating.append(
                    PlannedTurn(listener, TurnKind.RAISE, turn.labels)
                )
            else:
                alternating.append(PlannedTurn(listener, TurnKind.ACK, ()))
        alternating.append(turn)

    return tuple(alternating)


def _mark_brief(
    turns: tuple[PlannedTurn, ...], session: SessionView
) -> tuple[PlannedTurn, ...]:
    """The turns, those that go on about the entity just named marked brief."""

    entity_of = _entity_of(session)

    marked = []
    # The entities the last state was about, kept across a raise or an ack,
    # and those the raise just before asked about.
    stated: set[EntityView] = set()
    asked: set[EntityView] = set()
    for turn in turns:
        entities = {entity_of[label] for label in turn.labels}
        # A turn about several entities has no one mention to shorten, though
        # every unit is of one entity today. A rider is stated by naming its
        # entity in full.
        if (
            turn.kind in (TurnKind.RAISE, TurnKind.STATE)
            and len(entities) == 1
            and not turn.riders
            and (entities == stated or entities == asked)
        ):
            turn = replace(turn, brief=next(iter(entities)).mention)
        marked.append(turn)

        asked = entities if turn.kind is TurnKind.RAISE else set()
        if turn.kind is TurnKind.STATE:
            stated = entities
        elif turn.kind not in (TurnKind.RAISE, TurnKind.ACK):
            stated = set()

    return tuple(marked)


def _mark_purpose(
    turns: tuple[PlannedTurn, ...], pack: LoadedPack
) -> tuple[PlannedTurn, ...]:
    """The turns, the starter's first after the intros saying why."""

    # The starter always says done, so it has a turn that isn't an intro.
    first = next(
        index
        for index, turn in enumerate(turns)
        if turn.speaker == pack.started_by and turn.kind is not TurnKind.INTRO
    )
    turn = turns[first]
    # An ack says nothing else, so it says why; any other turn begins with it.
    if turn.kind is TurnKind.ACK:
        turn = replace(turn, kind=TurnKind.PURPOSE)
    else:
        turn = replace(turn, purpose_first=True)

    return (*turns[:first], turn, *turns[first + 1 :])


def _mark_lead(
    turns: tuple[PlannedTurn, ...], session: SessionView
) -> tuple[PlannedTurn, ...]:
    """The turns, each state about an entity nobody brought up marked lead."""

    entity_of = _entity_of(session)

    marked = []
    # The entities of the last turn that had labels, and the turn just before.
    talked: set[EntityView] = set()
    before: PlannedTurn | None = None
    for turn in turns:
        entities = {entity_of[label] for label in turn.labels}
        # A raise has brought the topic up already.
        if (
            turn.kind is TurnKind.STATE
            and (before is None or before.kind is not TurnKind.RAISE)
            and not entities <= talked
        ):
            turn = replace(turn, lead=True)
        marked.append(turn)

        if turn.labels:
            talked = entities
        before = turn

    return tuple(marked)


def _entity_of(session: SessionView) -> dict[str, EntityView]:
    """Each disclosure's entity, by its label in the session."""

    return {
        disclosure.label: disclosure.entity
        for disclosure in session.disclosures
    }


def double_disclosures(
    session: SessionView,
) -> dict[str, tuple[DisclosureView, DisclosureView]]:
    """Each half of a double disclosure, by its label, to the pair."""

    # The graph fold's test for two value nodes created in one session on one
    # pair (`evolve_trace`), read from the view: neither half is a READ.
    by_pair: dict[tuple[str, str], list[DisclosureView]] = {}
    for disclosure in session.disclosures:
        if disclosure.frame.action_type != READ:
            key = (disclosure.entity.handle, disclosure.relation)
            by_pair.setdefault(key, []).append(disclosure)

    return {
        disclosure.label: (both[0], both[1])
        for both in by_pair.values()
        if len(both) == 2
        for disclosure in both
    }


def _value(disclosure: DisclosureView) -> tuple[str | None, str | None]:
    """What the disclosure says: its value, or its link's target."""

    target = disclosure.target

    return disclosure.said, None if target is None else target.handle


def _acknowledgement(
    disclosure: DisclosureView, pack: LoadedPack
) -> tuple[PlannedTurn, PlannedTurn]:
    """A conflict's two turns, which state nothing and settle nothing."""

    if pack.wording is None:
        raise ValueError("the pack has no wording for the broker to read")

    entity = disclosure.entity
    about = pack.wording.noun_phrases[entity.type, disclosure.relation].format(
        holder=entity.mention
    )
    noticer = _speaker_of(pack.owner, pack)

    return (
        PlannedTurn(noticer, TurnKind.NOTICE, (), about=about),
        PlannedTurn(
            _other(noticer, pack), TurnKind.UNRESOLVED, (), about=about
        ),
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


def _stater(
    unit: list[DisclosureView], is_double: bool, pack: LoadedPack
) -> str:
    """The speaker who states the unit."""

    # A double disclosure's halves may have different sources, so either
    # half's speaker states it; any other unit is its first disclosure's.
    for disclosure in unit if is_double else unit[:1]:
        if disclosure.frame.source_kind is SourceKind.SPEAKER:
            return disclosure.frame.source

    # A document doesn't talk: the speaker for the actor it quotes reads it
    # out, the first's when a pair holds two documents.
    return _speaker_of(unit[0].frame.initiator, pack)


def _speaker_of(actor: str, pack: LoadedPack) -> str:
    """The first declared speaker who represents the actor."""

    for speaker in pack.speakers.values():
        if speaker.represents == actor:
            return speaker.id

    raise ValueError(f"no speaker represents {actor}")


def _other(speaker: str, pack: LoadedPack) -> str:
    """The first declared speaker who isn't `speaker`."""

    return next(other for other in pack.speakers if other != speaker)
