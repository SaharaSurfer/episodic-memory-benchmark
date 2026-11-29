from dataclasses import replace

from mbench.challenge.construction import (
    Challenge,
    Lookalike,
    LookalikeOrigin,
    NoCandidateLeft,
    SlotPoint,
    construct_challenge,
)
from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.config import BenchmarkConfig, parse_config
from mbench.core.folds.graph import Pair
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
from mbench.packs.spec import LoadedMutateStep, LoadedOneOf, LoadedPack
from tests.benchmark_config import SMALL
from tests.challenge.writer import CONDITION_UNASKED, PACK

CONFIG = parse_config(SMALL)
# The test config with no lure ever updated, for tests of a lure itself.
NO_LURE_UPDATES = replace(
    CONFIG, challenge=replace(CONFIG.challenge, lure_update_probability=0.0)
)

# The answerable, latest cell at hops 0 with no lures, at one version: every
# relation of an installed telescope holds one value, so it always finds a
# target.
ONE_VERSION = ChallengeSpec(
    versions=1, mode=Mode.LATEST, lures=0, status=Status.ANSWERABLE, hops=0
)
TWO_VERSIONS = ChallengeSpec(
    versions=2, mode=Mode.LATEST, lures=0, status=Status.ANSWERABLE, hops=0
)
THREE_VERSIONS = replace(TWO_VERSIONS, versions=3)
FOUR_VERSIONS = replace(TWO_VERSIONS, versions=4)

# Task seeds a placement rule is checked over.
SEEDS = 30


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


def backbone_lookalike(entity: NodeId, *, lure: bool) -> Lookalike:
    """A lookalike the backbone made, a lure or not."""

    return Lookalike(entity, LookalikeOrigin.BACKBONE, lure=lure)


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


def built_unless_placement_ran_out(
    base: Log,
    spec: ChallengeSpec,
    *,
    pack: LoadedPack = PACK,
    task_seed: int = 0,
) -> Challenge | None:
    """The challenge built; None if every kept candidate found no point."""

    outcome = construct_challenge(base, pack, CONFIG, spec, task_seed)

    # Top-ups placed one by one may take the last sessions first, which
    # fails the target: restarts don't rescue it yet.
    if isinstance(outcome, NoCandidateLeft):
        assert_placement_ran_out(outcome)
        return None

    return outcome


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
