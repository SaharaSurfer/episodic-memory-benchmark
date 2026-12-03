import functools
from dataclasses import replace

from mbench.challenge._backbone import Backbone
from mbench.challenge._conflict import place_conflict
from mbench.challenge._days import days_on
from mbench.challenge._decoys import place_decoys
from mbench.challenge._extensions import (
    Extended,
    place_extension,
    top_up_pair,
)
from mbench.challenge._ladder import Stopped, alternatives
from mbench.challenge._lures import place_lure
from mbench.challenge._merge import Slot, SlotKind
from mbench.challenge._partial_log import PartialMergedLog
from mbench.challenge._placed import Placed
from mbench.challenge._recipes import (
    CONFLICT,
    LURE_UPDATE,
    TOP_UP,
    Transition,
)
from mbench.challenge._recorder import Recorder
from mbench.challenge._refusals import LureUpdateFailure, PlacementRefusal
from mbench.challenge._targets import Candidate, base_reads
from mbench.challenge.spec import ChallengeSpec, Status
from mbench.config import ChallengeNumbers
from mbench.core.records.ids import NodeId
from mbench.core.records.seeds import fork_seed, fork_stream
from mbench.core.regeneration_log import Level
from mbench.core.values.protocol import ValueClass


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

    # A first attempt draws as one never restarted; each restart draws
    # anew, every stream of it, or it would make what failed again.
    attempt_seed = (
        task_seed if restart == 0 else fork_seed(task_seed, "restart", restart)
    )

    partial = PartialMergedLog(
        backbone.log,
        backbone.pack,
        attempt_seed,
        {
            SlotKind.UPDATE: numbers.update_slots,
            SlotKind.INIT: numbers.init_slots,
            SlotKind.DOUBLE_DISCLOSURE: numbers.double_disclosure_slots,
        },
    )
    # A backbone lure on a day offset is counted while its day may still
    # meet gold's, so it is kept apart before anything else is placed.
    if not _backbone_lures_apart(partial, target):
        recorder.placement_refused(PlacementRefusal.DATE_INFEASIBLE)
        return None

    # Every value the held pair holds, the injected ones included, which an
    # injected lure's value is kept off.
    asked = (target.holder.entity, target.holder.relation)
    held = set(partial.values_on(asked))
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
        pair = top_up_pair(
            partial, target, later=writes - index - 1, conflict=conflicting
        )
        # What the pair's room guarantees: the filter found it for the first
        # write, and room for the first is room for each.
        assert pair.sessions, target
        value = place_extension(
            partial,
            pair,
            frozenset(earlier),
            Slot(top_up.slot, index),
            recorder,
        )
        if value is None:
            return None
        earlier.add(value)
        held.add(value)

    if conflicting:
        (contest,) = CONFLICT.steps
        assert contest.transition is Transition.CONTEST
        # What the pair's room guarantees: the last top-up left a live
        # session after the last touch.
        assert target.holder.room.sessions(
            partial.last_write(asked), later=0, conflict=True
        ), target
        contested = place_conflict(
            partial, target, frozenset(earlier), Slot(contest.slot, 0), recorder
        )
        if contested is None:
            return None
        held.update(contested)

    # Then the lures the backbone didn't make, each an INIT in a slot of its
    # own, with its forced tail in slots of theirs, and the update drawn for
    # it. The config holds every grid cell's INITs.
    for ordinal in range(spec.lures - len(target.lures)):
        if not _place_lure_and_update(
            partial,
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
            recorder,
        ):
            return None

    # Last, every slot the cell left: decoys, which never fail the target.
    decoys = place_decoys(
        partial, backbone, target, frozenset(held), numbers, task_seed, recorder
    )

    return replace(partial.placed(), decoys=decoys)


def _backbone_lures_apart(partial: PartialMergedLog, target: Candidate) -> bool:
    """Keep each backbone lure's day off the held pair's; False if one can't."""

    relation = target.holder.relation
    held = days_on(partial.graph(), (target.holder.entity, relation))
    # Any other relation's lures differ from it by value already.
    if held is None:
        return True

    for lure in target.lures:
        assert lure.end is not None, lure
        if not partial.keep_apart((lure.end, relation), held):
            return False

    return True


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
    target: Candidate,
    held: frozenset[ValueClass],
    updated: bool,
    numbers: ChallengeNumbers,
    recorder: Recorder,
) -> bool:
    """One more lure kept, with its update if drawn; False if none goes."""

    def built(
        build: int,
    ) -> PartialMergedLog | LureUpdateFailure | Stopped[None]:
        """The build tried on a trial of its own: the trial, or why not."""

        trial = partial.trial()
        end = place_lure(trial, target, held, numbers, recorder, build)
        # A lure out of near edits fails its target, rebuilt or not.
        if end is None:
            return Stopped(None)

        failure = (
            _place_lure_update(trial, target, held, end, recorder)
            if updated
            else None
        )

        return trial if failure is None else failure

    # The lure and its update are placed together, on a trial kept only
    # whole: an update with no point is no reason to keep its lure.
    kept = alternatives(
        recorder,
        Level.BINDING,
        (
            functools.partial(built, build)
            for build in range(1 + numbers.lure_rebuilds)
        ),
    )
    if kept is None:
        return False

    partial.adopt(kept)

    return True


def _place_lure_update(
    trial: PartialMergedLog,
    target: Candidate,
    held: frozenset[ValueClass],
    end: NodeId,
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
        _lure_pair(trial, target, end),
        # `Fresh` and `Off`: no earlier version on the lure's pair, and none
        # the held pair holds, so the lure stays one.
        held | trial.values_on((end, target.holder.relation)),
        trial.next_slot(update.slot),
        recorder,
    )
    if value is None:
        return LureUpdateFailure.UPDATE_UNPLACED

    return None


def _lure_pair(
    trial: PartialMergedLog, target: Candidate, end: NodeId
) -> Extended:
    """The lure's end pair, as an update after its last write moves it on."""

    base = trial.base
    pair = (end, target.holder.relation)
    # A fresh end's INIT writes the pair, so some injection does; a far
    # holder's, the backbone did, which may READ it too.
    last = trial.last_write(pair)
    reads = base_reads(base, pair)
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
