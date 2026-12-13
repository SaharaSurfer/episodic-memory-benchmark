from dataclasses import replace
from pathlib import Path

from mbench.build_pass import BuildSummary, CompleteAlready, write_batch
from mbench.challenge.construction import (
    Challenge,
    NoCandidateLeft,
    construct_challenge,
)
from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.config import BenchmarkConfig, Cell
from mbench.core.records.log import Log
from mbench.packs.spec import LoadedPack
from mbench.startup import Benchmark
from mbench.task import BatchParameters
from mbench.task_builder import TaskBuilder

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

# A dated cell of four versions asked through a hop, with two lures: its
# tasks fill the path, the lookalikes and the versions.
DATED_HOP_LURES = Cell(
    num_sessions=8,
    spec=ChallengeSpec(
        versions=4,
        mode=Mode.DATED,
        lures=2,
        status=Status.ANSWERABLE,
        hops=1,
    ),
)
# A conflicting task, whose gold is a set of two amounts.
CONFLICTING = (
    replace(SIMPLEST, spec=replace(SIMPLEST.spec, status=Status.CONFLICTING)),
    1,
)
# An absent task with counted lures, so its absence has lure relations.
ABSENT = (
    replace(
        DATED_HOP_LURES,
        spec=replace(DATED_HOP_LURES.spec, status=Status.ABSENT),
    ),
    0,
)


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


def write_mixed_batch(
    benchmark: Benchmark, out: Path, seed: int, resume: bool = False
) -> BuildSummary | CompleteAlready:
    """Write a batch of a filled cell and an unfilled one, two tasks each."""

    return write_batch(
        benchmark,
        BatchParameters(seed, (SIMPLEST, REFUSED), 2),
        out,
        builder=TaskBuilder(construction=refusing_one_cell),
        resume=resume,
    )
