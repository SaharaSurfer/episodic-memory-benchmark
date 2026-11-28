from mbench.challenge.construction import Challenge, construct_challenge
from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.config import BenchmarkConfig, parse_config
from mbench.core.records.log import Log
from mbench.packs.spec import LoadedPack
from tests.benchmark_config import SMALL
from tests.challenge.writer import PACK

CONFIG = parse_config(SMALL)

# The answerable, latest cell at hops 0 with no lures, at one version: every
# relation of an installed telescope holds one value, so it always finds a
# target.
ONE_VERSION = ChallengeSpec(
    versions=1, mode=Mode.LATEST, lures=0, status=Status.ANSWERABLE, hops=0
)
TWO_VERSIONS = ChallengeSpec(
    versions=2, mode=Mode.LATEST, lures=0, status=Status.ANSWERABLE, hops=0
)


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
