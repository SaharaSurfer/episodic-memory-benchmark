import random
from collections.abc import Callable, Iterator, Sequence

from mbench.core.records.ids import NodeId
from mbench.core.records.log import InitEvent, IntentStep, Log, MutateEvent
from mbench.packs.shapes import mutate_steps
from mbench.packs.spec import (
    Eta,
    LoadedIntentStep,
    LoadedMutateStep,
    LoadedPack,
    counts_from,
)

type Mirrored = tuple[IntentStep, LoadedMutateStep]


def written_in(log: Log, entity: NodeId) -> tuple[int, ...]:
    """The session of each write on the entity in the log, in log order."""

    # The INIT that made it, and each MUTATE or double disclosure on it. A
    # lone injection's instance holds no step group before it, so a step it
    # mirrors from later in an intent counts from the latest of these in an
    # earlier session: the shape check admits it only where the group
    # before it in its arc writes that entity.
    return tuple(
        record.session
        for record in log.records
        if (isinstance(record, InitEvent) and record.new_id == entity)
        or (isinstance(record, MutateEvent) and record.referent == entity)
    )


def window_admits(
    pack: LoadedPack, mirrored: IntentStep, counted_from: int, session: int
) -> bool:
    """Whether the mirrored step's window lets it land in the session."""

    if mirrored.step == 0:
        return True

    # A later step with no window runs in the session of the one before it.
    window = _step(pack, mirrored).window
    if window is None:
        return session == counted_from

    return (
        window.first_session(counted_from)
        <= session
        <= window.last_session(counted_from)
    )


def allowed_sessions(
    pack: LoadedPack,
    mirrored: IntentStep,
    offered: Sequence[int],
    writes: Sequence[int],
) -> tuple[int, ...]:
    """The offered sessions the window of a step injected alone allows."""

    # `writes` holds the session of each write on the step's entity.
    return tuple(
        session
        for session in offered
        if window_admits(pack, mirrored, counts_from(writes, session), session)
    )


def drawn_steps(
    pack: LoadedPack,
    accepts: Callable[[LoadedMutateStep], bool],
    instance: int,
    stream: random.Random,
    *,
    shaped: bool,
) -> Iterator[Mirrored]:
    """Each step the injection accepts, drawn uniformly among those left."""

    # A caller drops a step it can't use and takes the next: a redraw among
    # the rest.
    steps = _accepted(pack, accepts, instance, shaped=shaped)
    stream.shuffle(steps)

    yield from steps


def mirror(
    pack: LoadedPack,
    accepts: Callable[[LoadedMutateStep], bool],
    instance: int,
    counted_from: int,
    session: int,
    stream: random.Random,
    *,
    shaped: bool,
) -> Mirrored | None:
    """A step the injection accepts that may land in the session, drawn."""

    # For an injection whose session is drawn before its step.
    steps = [
        (intent_step, step)
        for intent_step, step in _accepted(
            pack, accepts, instance, shaped=shaped
        )
        if window_admits(pack, intent_step, counted_from, session)
    ]
    if not steps:
        return None

    return stream.choice(steps)


def eta(pack: LoadedPack, mirrored: IntentStep) -> Eta | None:
    """The mirrored step's ETA, if it is not first in its intent."""

    if mirrored.step == 0:
        return None

    return _step(pack, mirrored).eta


def _accepted(
    pack: LoadedPack,
    accepts: Callable[[LoadedMutateStep], bool],
    instance: int,
    *,
    shaped: bool,
) -> list[Mirrored]:
    """Every step the injection accepts, in the pack's order."""

    # Shaped, as the shape check judges a MUTATE injected alone: only a step
    # whose arc it leaves no step out of.
    return [
        (IntentStep(intent.name, number, instance), step)
        for intent, number, step in mutate_steps(pack, shaped=shaped)
        # A MUTATE has no links, so its ActionType is its whole shape.
        if accepts(step)
    ]


def _step(pack: LoadedPack, mirrored: IntentStep) -> LoadedIntentStep:
    """The intent step mirrored, a `one_of` whole, which holds its window."""

    return pack.intents[mirrored.intent].steps[mirrored.step]
