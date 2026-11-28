from mbench.core.records.ids import NodeId
from mbench.core.records.log import InitEvent, IntentStep, Log
from mbench.packs.spec import Eta, LoadedIntentStep, LoadedPack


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


def eta(pack: LoadedPack, mirrored: IntentStep) -> Eta | None:
    """The mirrored step's ETA, if it is not first in its intent."""

    if mirrored.step == 0:
        return None

    return _step(pack, mirrored).eta


def _step(pack: LoadedPack, mirrored: IntentStep) -> LoadedIntentStep:
    """The intent step mirrored, a `one_of` whole, which holds its window."""

    return pack.intents[mirrored.intent].steps[mirrored.step]
