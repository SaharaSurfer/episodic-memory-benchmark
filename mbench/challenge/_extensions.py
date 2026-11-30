import random
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass

from mbench.challenge._avoid import held_later
from mbench.challenge._merge import Slot, SlotPoint
from mbench.challenge._mirrored import (
    Mirrored,
    allowed_sessions,
    drawn_steps,
    written_in,
)
from mbench.challenge._partial_log import DryRun, PartialMergedLog, Refused
from mbench.challenge._recorder import Recorder
from mbench.challenge._refusals import PlacementRefusal
from mbench.challenge._targets import Candidate
from mbench.challenge._tries import Streams, retried
from mbench.core.folds.registry import true_value
from mbench.core.records.commands import (
    AgreeingDoubleDisclosureCommand,
    MutateCommand,
)
from mbench.core.records.ids import NodeId
from mbench.core.records.log import Log
from mbench.core.regeneration_log import Level
from mbench.core.step_groups import boundaries
from mbench.core.values.factory import FillRefusal
from mbench.core.values.protocol import ValueClass
from mbench.packs.spec import (
    LoadedMutateStep,
    LoadedPack,
    MutateAction,
    counts_from,
)


@dataclass(frozen=True)
class Extended:
    """A pair an injected MUTATE moves on, and where the sampler may put it."""

    entity: NodeId
    type: str
    relation: str
    # The sessions it may land in, each after the pair's last write's.
    sessions: tuple[int, ...]
    # The slot point just after each base READ disclosing the pair.
    reads: tuple[SlotPoint, ...]


def top_up_pair(
    partial: PartialMergedLog, target: Candidate, *, later: int = 0
) -> Extended:
    """A top-up uniform among sessions leaving room: its sets aren't uniform."""

    # `later` counts the target's writes still to follow this one, a
    # conflict the last of them; a decoy writes once and keeps none back.
    # Each top-up is offered only the sessions that leave that many later
    # live sessions, and its point is drawn uniformly among those offered:
    # so each is uniform among the sessions left to it, but the set of
    # sessions the top-ups take is not uniform, an early first leaving the
    # next more to draw from.
    holder = target.holder
    last = partial.after_last_write(target)

    # A pair takes one write a session, and only a live entity is written.
    # The reserve counts live sessions only: a window or a READ that rules
    # out a reserved one still refuses the later write at placement.
    live = tuple(s for s in holder.live_sessions if s > last.session)

    return Extended(
        holder.entity,
        holder.type,
        holder.relation,
        live[: max(len(live) - later, 0)],
        holder.reads,
    )


@dataclass(frozen=True)
class _Extending:
    """One extension of a pair being placed: what each point it tries reads."""

    partial: PartialMergedLog
    # Per session of the base, the sequence numbers a new record may follow.
    groups: Mapping[int, tuple[int, ...]]
    pack: LoadedPack
    pair: Extended
    avoided: frozenset[ValueClass]
    slot: Slot
    streams: Streams
    # The session of each write on the pair's entity before the step.
    writes: tuple[int, ...]
    agreeing: Sequence[tuple[str, str]] | None


def place_extension(
    partial: PartialMergedLog,
    base: Log,
    pack: LoadedPack,
    pair: Extended,
    avoided: frozenset[ValueClass],
    slot: Slot,
    task_seed: int,
    recorder: Recorder,
    agreeing: Sequence[tuple[str, str]] | None = None,
) -> ValueClass | None:
    """One more version of the pair kept off the avoided: its value, or None."""

    # Given the ordered pairs of sources it may cite, the version is an
    # agreeing double disclosure: both sources of a pair drawn state it.
    probe = partial.dry_run()
    extending = _Extending(
        partial,
        boundaries(base, pack),
        pack,
        pair,
        avoided,
        slot,
        Streams(task_seed, slot, pack),
        written_in(probe.merged().log, pair.entity),
        agreeing,
    )
    refused: list[PlacementRefusal] = []

    # Every session offered follows the pair's last write, so the pair holds
    # one value at each, which decides the steps that may move it on.
    current = None
    if pair.sessions:
        entry = probe.registry_at(SlotPoint(min(pair.sessions), -1)).entry(
            pair.entity
        )
        current = None if entry is None else true_value(entry, pair.relation)

    # The step first, then only the sessions its window allows. A step
    # allowing none, or refused at each point it allows, is dropped and
    # drawn again among the rest.
    steps = (
        ()
        if current is None
        else drawn_steps(
            pack,
            _extends(
                pack,
                pair,
                current,
                avoided,
                double_disclosure=agreeing is not None,
            ),
            probe.instance,
            extending.streams.mirror,
            shaped=True,
        )
    )
    for mirrored in steps:
        sessions = allowed_sessions(
            pack, mirrored[0], pair.sessions, extending.writes
        )
        if not sessions:
            recorder.placement_refused(PlacementRefusal.NO_LEGAL_SESSION)
            refused.append(PlacementRefusal.NO_LEGAL_SESSION)
            continue

        value = _placed(extending, mirrored, sessions, recorder, refused)
        if value is not None:
            retried(recorder, Level.SESSION, refused, placed=True)
            return value

    # The step is bound to its pair, so with no point left it fails. Each
    # try is either refused or kept, so a slot with no refusal reached no
    # check.
    if not refused:
        recorder.placement_refused(PlacementRefusal.NO_LEGAL_SESSION)
    retried(recorder, Level.SESSION, refused, placed=False)

    return None


def _extends(
    pack: LoadedPack,
    pair: Extended,
    current: ValueClass,
    avoided: frozenset[ValueClass],
    *,
    double_disclosure: bool,
) -> Callable[[LoadedMutateStep], bool]:
    """The test of a step that may move the pair on from its current value."""

    def extends(step: LoadedMutateStep) -> bool:
        """Whether the step's action moves the pair on from its value."""

        action = pack.action_types[step.action_type]
        if not (
            isinstance(action, MutateAction)
            and (action.referent_type, action.relation)
            == (pair.type, pair.relation)
        ):
            return False

        # An action fixing nothing takes any value its gate lets it start
        # from, so only the start is judged.
        if action.fixes is None:
            return action.takes((current, current))

        # A double disclosure names its value, which a status action fixes;
        # and a MUTATE never writes the value the pair holds.
        return (
            not double_disclosure
            and action.fixes != current
            and action.fixes not in avoided
            and action.takes((current, action.fixes))
        )

    return extends


def _placed(
    extending: _Extending,
    mirrored: Mirrored,
    sessions: Sequence[int],
    recorder: Recorder,
    refused: list[PlacementRefusal],
) -> ValueClass | None:
    """The mirrored step kept at the first point that takes it: its value."""

    pair, streams = extending.pair, extending.streams
    intent_step, step = mirrored

    for point in shuffled_points(extending.groups, sessions, streams.sampler):
        # The READ window, read off the base before the factory fills the
        # step, so its count doesn't rest on whether the fill fails. The
        # step follows the pair's last write, so no write comes between it
        # and a later READ of the pair, whose value it would replace.
        if any(point < read for read in pair.reads):
            recorder.placement_refused(PlacementRefusal.READ_WINDOW)
            refused.append(PlacementRefusal.READ_WINDOW)
            continue

        # A step is a dry run of its own, so each point opens its own.
        run = extending.partial.dry_run()
        value = _drawn_value(extending, step, run, point)
        if value is None:
            continue
        if isinstance(value, PlacementRefusal):
            recorder.placement_refused(value)
            refused.append(value)
            continue

        outcome = run.step(
            point,
            extending.slot,
            _command(extending, step, point, value),
            intent_step,
            counted_from=counts_from(extending.writes, point.session),
        )
        if isinstance(outcome, Refused):
            recorder.placement_refused(outcome.reason)
            refused.append(outcome.reason)
            continue

        extending.partial.keep(run)
        return value

    return None


def _drawn_value(
    extending: _Extending, step: LoadedMutateStep, run: DryRun, point: SlotPoint
) -> ValueClass | PlacementRefusal | None:
    """The value the step writes at the point; None if it can't move it."""

    pair = extending.pair
    registry = run.registry_at(point)
    entry = registry.entry(pair.entity)
    if entry is None or true_value(entry, pair.relation) is None:
        return None

    # An injection lands mid-history, so besides what its recipe rules out
    # it avoids every identifier held after it: the registry at the point
    # sees only those before.
    later = held_later(
        run.after(point), registry, extending.pack, pair.type, pair.relation
    )
    avoided = extending.avoided | later

    # A status action writes the status it fixes.
    action = extending.pack.action_types[step.action_type]
    assert isinstance(action, MutateAction)
    if action.fixes is not None:
        if action.fixes in avoided:
            return PlacementRefusal.EXCLUSION_LIST_EMPTY
        return action.fixes

    # A fill holds only where it was drawn, so each point draws anew.
    value = extending.streams.factory.next_value(
        entry, pair.relation, {pair.relation: avoided}
    )
    if value is FillRefusal.EXCLUSION_LIST_EMPTY:
        return PlacementRefusal.EXCLUSION_LIST_EMPTY
    if isinstance(value, FillRefusal):
        return None

    return value


def _command(
    extending: _Extending,
    step: LoadedMutateStep,
    point: SlotPoint,
    value: ValueClass,
) -> MutateCommand | AgreeingDoubleDisclosureCommand:
    """The step's command writing the value at the point."""

    pair = extending.pair
    action = extending.pack.action_types[step.action_type]
    assert isinstance(action, MutateAction)

    if extending.agreeing is None:
        return MutateCommand(
            point.session,
            step.initiator,
            action.name,
            referent=pair.entity,
            # A status action writes the status it fixes, naming none.
            value=None if action.fixes is not None else value,
            source=step.source,
        )

    return AgreeingDoubleDisclosureCommand(
        point.session,
        step.initiator,
        action.name,
        pair.entity,
        value,
        extending.streams.sources.choice(extending.agreeing),
    )


def shuffled_points(
    groups: Mapping[int, tuple[int, ...]],
    sessions: Sequence[int],
    stream: random.Random,
) -> Iterator[SlotPoint]:
    """Every boundary of the sessions, sessions and boundaries shuffled."""

    # A session with no boundary listed offers only its start.
    shuffled = list(sessions)
    stream.shuffle(shuffled)

    # Sessions in shuffled order; within one, its boundaries in shuffled
    # order, so the first legal one is drawn uniformly among the legal.
    for session in shuffled:
        points = [
            SlotPoint(session, after) for after in groups.get(session, (-1,))
        ]
        stream.shuffle(points)
        yield from points
