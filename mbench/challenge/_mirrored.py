import random
from collections.abc import Callable

from mbench.core.records.ids import NodeId
from mbench.core.records.log import InitEvent, IntentStep, Log
from mbench.packs.spec import (
    Eta,
    LoadedIntentStep,
    LoadedMutateStep,
    LoadedOneOf,
    LoadedPack,
)


def made_in(log: Log, entity: NodeId) -> int:
    """The session an injected step's window and ETA count from."""

    # A one-step injection's instance holds no step before it, so a step it
    # mirrors from later in an intent counts from the step whose entity it
    # uses: the INIT that made the entity it acts on.
    for record in log.records:
        if isinstance(record, InitEvent) and record.new_id == entity:
            return record.session

    raise ValueError(f"no INIT in the log made {entity}")


def window_admits(
    pack: LoadedPack, mirrored: IntentStep, made: int, session: int
) -> bool:
    """Whether the mirrored step's window lets it land in the session."""

    if mirrored.step == 0:
        return True

    # A later step with no window runs in the session of the one before it.
    window = _step(pack, mirrored).window
    if window is None:
        return session == made

    return window.first_session(made) <= session <= window.last_session(made)


def mirror(
    pack: LoadedPack,
    accepts: Callable[[LoadedMutateStep], bool],
    instance: int,
    made: int,
    session: int,
    stream: random.Random,
) -> tuple[IntentStep, LoadedMutateStep] | None:
    """A step the injection accepts that may land in the session, drawn."""

    steps = [
        (intent_step, step)
        for intent in pack.intents.values()
        for number, top in enumerate(intent.steps)
        # A `one_of` is one step, whatever alternative ran.
        for step in (
            [s for alt in top.alternatives for s in alt.steps]
            if isinstance(top, LoadedOneOf)
            else [top]
        )
        # A MUTATE has no links, so its ActionType is its whole shape.
        if isinstance(step, LoadedMutateStep)
        and accepts(step)
        and window_admits(
            pack,
            intent_step := IntentStep(intent.name, number, instance),
            made,
            session,
        )
    ]
    if not steps:
        return None

    return stream.choice(steps)


def using(action: str) -> Callable[[LoadedMutateStep], bool]:
    """Whether a step uses the action."""

    return lambda step: step.action_type == action


def eta(pack: LoadedPack, mirrored: IntentStep) -> Eta | None:
    """The mirrored step's ETA, if it is not first in its intent."""

    if mirrored.step == 0:
        return None

    return _step(pack, mirrored).eta


def _step(pack: LoadedPack, mirrored: IntentStep) -> LoadedIntentStep:
    """The intent step mirrored, a `one_of` whole, which holds its window."""

    return pack.intents[mirrored.intent].steps[mirrored.step]
