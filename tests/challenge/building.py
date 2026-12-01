from collections import Counter, defaultdict
from collections.abc import Hashable, Iterable, Mapping
from dataclasses import replace
from enum import Enum
from typing import Any

from mbench.challenge.construction import (
    Challenge,
    ConstructionReport,
    FilterReason,
    Hop,
    Lookalike,
    LookalikeOrigin,
    NoCandidateLeft,
    Recorder,
    SlotPoint,
    TargetFailure,
    candidates,
    construct_challenge,
    kept,
)
from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.config import BenchmarkConfig, CueWeights, parse_config
from mbench.core.folds.graph import Pair, fold_trace
from mbench.core.records.ids import NodeId
from mbench.core.records.log import (
    CONTEST,
    Disclosure,
    InitEvent,
    IntentStep,
    Log,
    MutateEvent,
    Record,
)
from mbench.core.regeneration_log import Level, Outcome, Retry, Stage
from mbench.core.step_groups import boundaries
from mbench.packs.spec import (
    LoadedMutateStep,
    LoadedOneOf,
    LoadedPack,
)
from tests.benchmark_config import SMALL
from tests.challenge.writer import (
    CONDITION_UNASKED,
    NEAR_NAMED_CAMERA_MAGNIFICATION_ASKED,
    PACK,
    Writer,
    one_version_backbone,
)
from tests.packs.base.values import (
    EAST,
    EXTREME,
    HIGH,
    LOW,
    NORTH,
    P1,
    REFLEX,
    SOUTH,
)

CONFIG = parse_config(SMALL)


def with_restarts(restarts: int) -> BenchmarkConfig:
    """The test config with this many restarts of a failed target."""

    return replace(
        CONFIG, challenge=replace(CONFIG.challenge, restarts=restarts)
    )


# The test config with a failed target never placed anew, for tests that
# count what one placement of it does.
NO_RESTARTS = with_restarts(0)
# The test config with only the event forms weighing anything, so every
# cue drawn is an event where the session has one.
EVENTS_ALONE = replace(
    CONFIG,
    challenge=replace(
        CONFIG.challenge,
        cue_weights=CueWeights(event=1, coarse=0, exact=0, exact_share=0),
    ),
)
# The test config with no lure ever updated, for tests of a lure itself.
NO_LURE_UPDATES = replace(
    CONFIG, challenge=replace(CONFIG.challenge, lure_update_probability=0.0)
)


def near_edits(edits: int, *, restarts: int = 0) -> BenchmarkConfig:
    """The test config, no lure updated, a lure trying this many near edits.

    In one attempt unless restarts are named.
    """

    return replace(
        NO_LURE_UPDATES,
        challenge=replace(
            NO_LURE_UPDATES.challenge, near_edits=edits, restarts=restarts
        ),
    )


# The answerable, latest cell at hops 0 with no lures, at one version: every
# relation of an installed telescope holds one value, so it always finds a
# target.
ONE_VERSION = ChallengeSpec(
    versions=1, mode=Mode.LATEST, lures=0, status=Status.ANSWERABLE, hops=0
)
# As `ONE_VERSION`, asking one lure.
ONE_LURE = replace(ONE_VERSION, lures=1)
TWO_VERSIONS = ChallengeSpec(
    versions=2, mode=Mode.LATEST, lures=0, status=Status.ANSWERABLE, hops=0
)
THREE_VERSIONS = replace(TWO_VERSIONS, versions=3)
FOUR_VERSIONS = replace(TWO_VERSIONS, versions=4)

# Task seeds a placement rule is checked over.
SEEDS = 30
# Task seeds a cell on a hand-written backbone is checked over, where every
# seed builds and the check pins what was said where.
FEW_SEEDS = range(8)

# A named camera's telescope's magnification, topped up to two versions,
# with one lure: a hop, a lure and a top-up.
HOP_LURE_TOP_UP = replace(ONE_LURE, versions=2, hops=1)


class HopLureTopUp:
    """A backbone for `HOP_LURE_TOP_UP`: who is who, and what was said where.

    Session 1 installs the held telescope at low and a far one at high;
    session 2 mounts the named camera on the held one; session 3 reads the
    far one; session 4 installs a third at extreme, read in 5 and 6. Either
    far telescope may take the lure's camera. The pack weighs no decoy, so
    nothing else is injected.
    """

    pack = NEAR_NAMED_CAMERA_MAGNIFICATION_ASKED

    def __init__(self) -> None:
        """Write it."""

        writer = Writer(self.pack)
        self.held = writer.install(1, NORTH, magnification=LOW)
        self.south = writer.install(1, SOUTH, magnification=HIGH)
        self.camera = writer.attach(self.held, 2, model=P1)
        writer.read(self.south, 3)
        self.east = writer.install(4, EAST, magnification=EXTREME)
        writer.read(self.east, 5)
        writer.read(self.east, 6)
        self.log = writer.log
        # Where each far telescope's magnification was said, and its value.
        self.said = {self.south: {1, 3}, self.east: {4, 5, 6}}
        self.values = {self.south: HIGH, self.east: EXTREME}


def built(
    base: Log,
    spec: ChallengeSpec,
    *,
    pack: LoadedPack = PACK,
    task_seed: int = 0,
    config: BenchmarkConfig = CONFIG,
) -> Challenge:
    """The challenge built on the base log, failing if none is."""

    outcome = construct_challenge(base, pack, config, spec, task_seed)
    assert isinstance(outcome, Challenge), outcome

    return outcome


def init_slots(slots: int) -> BenchmarkConfig:
    """The test config with these INIT slots, its grid asking one lure."""

    # No lure is updated, so a lure's own slots are all it takes. A grid of
    # one lure at most needs one INIT slot, but a cell off it may still be
    # asked for.
    grid = replace(NO_LURE_UPDATES.grid, lures=(0, 1), hops=(0,))
    challenge = replace(NO_LURE_UPDATES.challenge, init_slots=slots)

    return replace(NO_LURE_UPDATES, grid=grid, challenge=challenge)


def two_versions_over_seeds(
    base: Log, pack: LoadedPack = CONDITION_UNASKED
) -> list[Challenge]:
    """The challenges built at two versions on the base log, one per seed."""

    return [
        built(base, TWO_VERSIONS, pack=pack, task_seed=seed)
        for seed in range(SEEDS)
    ]


def three_versions_on_one(
    config: BenchmarkConfig, task_seed: int
) -> Challenge | NoCandidateLeft:
    """The one-version backbone topped up to three, under the config."""

    base, _ = one_version_backbone()

    return construct_challenge(
        base, CONDITION_UNASKED, config, THREE_VERSIONS, task_seed
    )


def read_out_of_its_window(writer: Writer) -> NodeId:
    """A telescope whose one top-up a READ after its window always refuses."""

    scope = writer.install(1)
    # Neither writes on it, so the window counts from its install.
    writer.attach(scope, 2)
    writer.attach(scope, 3, model=REFLEX)
    # Says the magnification is low, after the window's last session, so it
    # pushes the top-up out of the window.
    writer.read(scope, 4)

    return scope


def window_points(log: Log) -> int:
    """How many points of sessions 2 and 3, a read-out telescope's window."""

    # Every one comes before the READ, so each is tried and refused.
    groups = boundaries(log, PACK)

    return len(groups[2]) + len(groups[3])


def retries_at(
    outcome: Challenge | NoCandidateLeft, level: Level
) -> tuple[Retry, ...]:
    """The construction's retries at the ladder level, in order."""

    return tuple(
        retry for retry in outcome.report.retries if retry.level is level
    )


def assert_shares(drawn: Counter[Any], weights: Mapping[Any, float]) -> None:
    """Each kind's share of the draws within three deviations of its weight."""

    # The kinds are checked equal as drawn, so their types are left free:
    # a mapping's keys are invariant, and the weights' are often narrower.
    total = drawn.total()
    assert total > 30, drawn
    assert set(drawn) == set(weights), drawn
    for kind, weight in weights.items():
        expected = weight / sum(weights.values())
        spread = 3 * (expected * (1 - expected) / total) ** 0.5
        assert abs(drawn[kind] / total - expected) < spread, (kind, drawn)


def assert_even_shares[T: Hashable](drawn: Counter[T], kinds: set[T]) -> None:
    """Each kind drawn, its share within three standard deviations of even."""

    total = drawn.total()
    assert set(drawn) == kinds, drawn
    expected = 1 / len(kinds)
    spread = 3 * (expected * (1 - expected) / total) ** 0.5
    for kind in kinds:
        assert abs(drawn[kind] / total - expected) < spread, (kind, drawn)


def writes_per_entity(records: Iterable[Record]) -> dict[NodeId, list[int]]:
    """Per entity, the session of each write on it in the records."""

    # The INIT that made it, and each MUTATE or double disclosure on it.
    writes: defaultdict[NodeId, list[int]] = defaultdict(list)
    for record in records:
        if isinstance(record, InitEvent):
            writes[record.new_id].append(record.session)
        elif isinstance(record, MutateEvent):
            writes[record.referent].append(record.session)

    return writes


def failed_edits(
    outcome: Challenge | NoCandidateLeft,
) -> list[tuple[Enum, Outcome]]:
    """Each binding-level retry's reason and outcome, in order."""

    retries = retries_at(outcome, Level.BINDING)
    # Another edit changes the injection, which the challenge holds.
    assert all(retry.changes_content for retry in retries)

    return [(retry.reason, retry.outcome) for retry in retries]


def restarted(outcome: Outcome) -> Retry:
    """The record of one restart of a target whose placement failed."""

    return Retry(
        Stage.CHALLENGE_CONSTRUCTION,
        Level.TARGET,
        TargetFailure.PLACEMENT_FAILED,
        outcome,
        changes_content=True,
    )


def given_up(outcome: Outcome) -> Retry:
    """The record of a target given up once its restarts are spent."""

    return Retry(
        Stage.CHALLENGE_CONSTRUCTION,
        Level.TARGET,
        TargetFailure.NO_RESTART_LEFT,
        outcome,
        changes_content=True,
    )


def refused(report: ConstructionReport) -> dict[FilterReason, int]:
    """The report's refusals by reason, leaving out the reasons at 0."""

    return {reason: count for reason, count in report.refusals.items() if count}


# A candidate by the entity named, the path walked and the relation asked.
type CandidateKey = tuple[NodeId, tuple[Hop, ...], str]


def judged(
    base: Log, spec: ChallengeSpec, pack: LoadedPack = PACK
) -> dict[CandidateKey, FilterReason | None]:
    """Per candidate listed on the base, the filter's reason; None if kept."""

    reasons: dict[CandidateKey, FilterReason | None] = {}
    graph = fold_trace(base.records, pack)

    # The latest version is asked, as under latest mode and conflicting; a
    # dated draw would need the task seed.
    assert spec.mode is Mode.LATEST or spec.status is Status.CONFLICTING, spec

    for candidate in candidates(base, graph, pack, spec.hops):
        recorder = Recorder()
        passed = kept(
            [candidate], spec, CONFIG.challenge, spec.versions - 1, recorder
        )
        key = (candidate.named, candidate.path, candidate.holder.relation)
        # Judged alone, a refused candidate has the one reason.
        reasons[key] = (
            None if passed else next(iter(refused(recorder.freeze(None))))
        )

    return reasons


def backbone_lookalike(entity: NodeId, *, lure: bool) -> Lookalike:
    """A lookalike the backbone made, a lure or not, at hops 0."""

    return Lookalike(entity, LookalikeOrigin.BACKBONE, lure=lure, end=entity)


def top_up_points(challenges: list[Challenge]) -> set[SlotPoint]:
    """Every point the challenges' top-ups took."""

    return {
        injection.point
        for challenge in challenges
        for injection in challenge.injection_log
    }


def assert_placement_ran_out(outcome: NoCandidateLeft) -> None:
    """Fail unless the filter kept a candidate whose placement then failed."""

    report = outcome.report

    # A kept candidate that builds nothing found no point for a step.
    assert report.candidates > sum(report.refusals.values()), report


def touches(record: Record, pair: Pair) -> bool:
    """Whether the record writes or discloses the pair."""

    entity, relation = pair
    match record:
        case InitEvent(new_id=written) | MutateEvent(referent=written):
            return written == entity and relation in record.writes
        case Disclosure():
            return (record.entity, record.relation) == pair

    return False


def contests(challenge: Challenge, pair: Pair) -> list[int]:
    """Where in the merged log a CONTEST event writes the pair."""

    return [
        index
        for index, record in enumerate(challenge.merged_log.records)
        if isinstance(record, MutateEvent)
        and record.action_type == CONTEST
        and touches(record, pair)
    ]


def mutate_steps(
    pack: LoadedPack, mirrored: IntentStep
) -> list[LoadedMutateStep]:
    """The MUTATE steps at the intent step, a `one_of`'s alternatives too."""

    top = pack.intents[mirrored.intent].steps[mirrored.step]
    steps = (
        [step for alt in top.alternatives for step in alt.steps]
        if isinstance(top, LoadedOneOf)
        else [top]
    )

    return [step for step in steps if isinstance(step, LoadedMutateStep)]
