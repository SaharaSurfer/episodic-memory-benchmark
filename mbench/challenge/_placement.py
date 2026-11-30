from dataclasses import replace

from mbench.challenge._backbone import Backbone
from mbench.challenge._conflict import place_conflict
from mbench.challenge._decoys import place_decoys
from mbench.challenge._extensions import (
    Extended,
    place_extension,
    top_up_pair,
)
from mbench.challenge._lures import place_lure
from mbench.challenge._merge import Slot, SlotKind
from mbench.challenge._partial_log import (
    PartialMergedLog,
    Placed,
)
from mbench.challenge._recipes import (
    CONFLICT,
    LURE_UPDATE,
    TOP_UP,
    Transition,
)
from mbench.challenge._recorder import Recorder
from mbench.challenge._refusals import LureUpdateFailure
from mbench.challenge._targets import (
    Candidate,
    base_touches,
    written_pairs,
)
from mbench.challenge._tries import retried
from mbench.challenge.spec import ChallengeSpec, Status
from mbench.config import ChallengeNumbers
from mbench.core.folds.graph import fold_trace
from mbench.core.records.ids import NodeId
from mbench.core.records.log import Log
from mbench.core.records.seeds import fork_seed, fork_stream
from mbench.core.regeneration_log import Level
from mbench.core.values.protocol import ValueClass
from mbench.packs.spec import (
    LoadedPack,
)


def place_injections(
    backbone: Backbone,
    target: Candidate,
    spec: ChallengeSpec,
    numbers: ChallengeNumbers,
    task_seed: int,
    restart: int,
    recorder: Recorder,
) -> Placed | None:
    """The cell's injections on the target, in order; None if one won't go."""

    base, pack = backbone.log, backbone.pack
    # A first attempt draws as one never restarted; each restart draws
    # anew, every stream of it, or it would make what failed again.
    attempt_seed = (
        task_seed if restart == 0 else fork_seed(task_seed, "restart", restart)
    )

    partial = PartialMergedLog(
        base,
        pack,
        attempt_seed,
        {
            SlotKind.UPDATE: numbers.update_slots,
            SlotKind.INIT: numbers.init_slots,
            SlotKind.DOUBLE_DISCLOSURE: numbers.double_disclosure_slots,
        },
    )
    # Every value the held pair holds, the injected ones included, which an
    # injected lure's value is kept off.
    held = {node.value for node in target.holder.chain}
    # `Fresh`: no earlier version on the pair; and no value a lure's end
    # pair holds, so each lure stays one.
    earlier = held | target.lure_values

    # The filter kept only a pair short of the cell with the slots and the
    # sessions its top-ups need.
    missing = spec.versions - len(target.holder.chain)
    (top_up,) = TOP_UP.steps
    # The one transition a top-up makes: a MUTATE on the asked pair.
    assert top_up.transition is Transition.EXTEND

    # Least flexible first: the top-ups, each in a slot of its own, then the
    # conflict after them. No step is undone, so one that finds no point
    # fails the target; each top-up leaves room for the writes after it.
    conflicting = spec.status is Status.CONFLICTING
    writes = missing + int(conflicting)
    for index in range(missing):
        pair = top_up_pair(partial, target, later=writes - index - 1)
        # The filter counted the room for every write, and each top-up kept
        # back the rest of it, so none runs out of later sessions.
        assert pair.sessions, target
        value = place_extension(
            partial,
            base,
            pack,
            pair,
            frozenset(earlier),
            Slot(top_up.slot, index),
            attempt_seed,
            recorder,
        )
        if value is None:
            return None
        earlier.add(value)
        held.add(value)

    if conflicting:
        (contest,) = CONFLICT.steps
        assert contest.transition is Transition.CONTEST
        # The last top-up left the latest live session, after the last touch.
        touched = max(
            partial.after_last_write(target), target.holder.last_touch
        )
        assert any(
            session > touched.session for session in target.holder.live_sessions
        ), target
        contested = place_conflict(
            partial,
            base,
            pack,
            target,
            frozenset(earlier),
            Slot(contest.slot, 0),
            attempt_seed,
            recorder,
        )
        if contested is None:
            return None
        held.update(contested)

    # Then the lures the backbone didn't make, each an INIT in a slot of its
    # own, with its forced tail in slots of theirs, and the update drawn for
    # it. The config holds every grid cell's INITs, so a cell beyond them is
    # no grid's.
    lures = range(spec.lures - len(target.lures))
    if len(lures) > numbers.init_slots:
        return None
    for ordinal in lures:
        if not _place_lure_and_update(
            partial,
            base,
            pack,
            target,
            frozenset(held),
            # A relation no MUTATE writes gives no lure a chain, nor the
            # named entity, so there is no update to draw; nor is there one
            # where no MUTATE writing it may be injected.
            target.holder.extendable
            # Read off the task seed, never the attempt's, so that how often
            # a cell fails says nothing of lure chains.
            and lure_updated(task_seed, ordinal, numbers),
            numbers,
            attempt_seed,
            recorder,
        ):
            return None

    # Last, every slot the cell left: decoys, which never fail the target.
    decoys = place_decoys(
        partial,
        backbone,
        target,
        frozenset(held),
        numbers,
        task_seed,
        attempt_seed,
        recorder,
    )

    return replace(partial.placed(), decoys=decoys)


def lure_updated(
    task_seed: int, ordinal: int, numbers: ChallengeNumbers
) -> bool:
    """Whether the injected lure at the ordinal gets an update."""

    # Read off the task seed and the config alone, never the cell, so a
    # lure's chain says nothing about the cell. A lure rebuilt keeps it.
    stream = fork_stream(task_seed, "lure_update", ordinal)

    return stream.random() < numbers.lure_update_probability


def _place_lure_and_update(
    partial: PartialMergedLog,
    base: Log,
    pack: LoadedPack,
    target: Candidate,
    held: frozenset[ValueClass],
    updated: bool,
    numbers: ChallengeNumbers,
    task_seed: int,
    recorder: Recorder,
) -> bool:
    """One more lure kept, with its update if drawn; False if none goes."""

    failed: list[LureUpdateFailure] = []

    # The lure and its update are placed together, on a trial kept only
    # whole: an update with no point is no reason to keep its lure.
    for build in range(1 + numbers.lure_rebuilds):
        trial = partial.trial()
        end = place_lure(
            trial,
            base,
            pack,
            target,
            held,
            numbers,
            task_seed,
            recorder,
            build,
        )
        # A lure out of near edits fails its target, rebuilt or not.
        if end is None:
            break

        failure = (
            _place_lure_update(
                trial, base, pack, target, held, end, task_seed, recorder
            )
            if updated
            else None
        )
        if failure is not None:
            failed.append(failure)
            continue

        partial.adopt(trial)
        retried(recorder, Level.BINDING, failed, placed=True)
        return True

    retried(recorder, Level.BINDING, failed, placed=False)

    return False


def _place_lure_update(
    trial: PartialMergedLog,
    base: Log,
    pack: LoadedPack,
    target: Candidate,
    held: frozenset[ValueClass],
    end: NodeId,
    task_seed: int,
    recorder: Recorder,
) -> LureUpdateFailure | None:
    """The update of the lure's end pair kept on the trial; why not, if not."""

    (update,) = LURE_UPDATE.steps
    # The one transition an update makes: a MUTATE on the lure's end pair.
    assert update.transition is Transition.EXTEND

    # The lure's tail may take update slots, leaving none for it.
    if trial.slots_left(update.slot) < 1:
        return LureUpdateFailure.NO_UPDATE_SLOT

    value = place_extension(
        trial,
        base,
        pack,
        _lure_pair(trial, base, target, end),
        # `Fresh` and `Off`: no earlier version on the lure's pair, and none
        # the held pair holds, so the lure stays one.
        held | _values(trial, pack, target, end),
        trial.next_slot(update.slot),
        task_seed,
        recorder,
    )
    if value is None:
        return LureUpdateFailure.UPDATE_UNPLACED

    return None


def _lure_pair(
    trial: PartialMergedLog, base: Log, target: Candidate, end: NodeId
) -> Extended:
    """The lure's end pair, as an update after its last write moves it on."""

    placed = trial.placed()
    pair = (end, target.holder.relation)
    # A fresh end's INIT writes the pair, so some injection does; a far
    # holder's, the backbone did, which may READ it too.
    base_write, reads = base_touches(base, pair)
    last = max(
        (
            *(() if base_write is None else (base_write,)),
            *(
                injection.point
                for injection in placed.injections
                if pair in written_pairs(injection.accepted)
            ),
        )
    )
    # Sessions are numbered from 1, so the highest is the scenario's length.
    sessions = max(base.sessions, default=0)

    # Legality refuses a session its end is no longer live in. The end is of
    # the held type.
    return Extended(
        end,
        target.holder.type,
        target.holder.relation,
        tuple(range(last.session + 1, sessions + 1)),
        reads,
    )


def _values(
    trial: PartialMergedLog, pack: LoadedPack, target: Candidate, end: NodeId
) -> frozenset[ValueClass]:
    """Every value the lure's end pair holds on the trial so far."""

    log = trial.placed().merged.log
    graph = fold_trace(log.records, pack)

    return frozenset(
        node.value for node in graph.update_chain((end, target.holder.relation))
    )
