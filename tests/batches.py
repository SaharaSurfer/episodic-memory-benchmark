from dataclasses import replace
from pathlib import Path

from mbench.challenge.construction import (
    Challenge,
    NoCandidateLeft,
    construct_challenge,
)
from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.config import BenchmarkConfig, Cell
from mbench.core.records.log import Log
from mbench.packs.spec import LoadedPack
from mbench.saved_task import write_batch
from mbench.startup import Benchmark
from mbench.task import BatchParameters

# The simplest cell: one version, asked with no time, no lures, no hop.
SIMPLEST = Cell(
    num_sessions=8,
    spec=ChallengeSpec(
        versions=1,
        mode=Mode.LATEST,
        lures=0,
        status=Status.ANSWERABLE,
        hops=0,
    ),
)
# A cell whose tasks no backbone takes in the batch tests.
REFUSED = Cell(num_sessions=8, spec=replace(SIMPLEST.spec, versions=2))


def refusing_one_cell(
    base: Log,
    pack: LoadedPack,
    config: BenchmarkConfig,
    spec: ChallengeSpec,
    task_seed: int,
) -> Challenge | NoCandidateLeft:
    """Construction, finding no candidate for the refused cell only."""

    outcome = construct_challenge(base, pack, config, spec, task_seed)
    if spec == REFUSED.spec:
        return NoCandidateLeft(outcome.report)

    return outcome


def write_mixed_batch(benchmark: Benchmark, out: Path, seed: int) -> None:
    """Write a batch of a filled cell and an unfilled one, two tasks each."""

    write_batch(
        benchmark,
        BatchParameters(seed, (SIMPLEST, REFUSED), 2),
        out,
        construction=refusing_one_cell,
    )
