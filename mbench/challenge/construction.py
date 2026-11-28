from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

from mbench.challenge._targets import Candidate, candidates, first_refusal
from mbench.challenge._targets import FilterReason as FilterReason
from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.config import BenchmarkConfig
from mbench.core.folds.graph import Graph, fold_trace
from mbench.core.records.frozen import freeze_fields
from mbench.core.records.log import AcceptedCommand, Log
from mbench.core.values.protocol import ValueClass
from mbench.packs.spec import LoadedPack


@dataclass(frozen=True)
class Anchor:
    """How a question names an entity: its type and its anchor's values."""

    type: str
    values: Mapping[str, ValueClass]

    def __post_init__(self) -> None:
        """Hold the values read-only."""

        freeze_fields(self)


@dataclass(frozen=True)
class Selector:
    """What a question picks out: the named entity and the relation asked."""

    anchor: Anchor
    relation: str


@dataclass(frozen=True)
class TargetSpec:
    """What question formulation reads, and nothing it could infer gold from."""

    selector: Selector


@dataclass(frozen=True)
class EvaluationKey:
    """What evaluation reads: the answer, and the sessions that hold it."""

    gold: ValueClass
    # Every session the gold value node was written or re-said in, in order.
    evidence: tuple[int, ...]


@dataclass(frozen=True)
class ConstructionReport:
    """What one call logs, whether or not it built a challenge."""

    # Every candidate listed on G_base, kept or refused.
    candidates: int
    refusals: Mapping[FilterReason, int]

    def __post_init__(self) -> None:
        """Hold the counts read-only."""

        freeze_fields(self)


@dataclass(frozen=True)
class Challenge:
    """A target on a backbone, the history it is asked about, and its key."""

    target_spec: TargetSpec
    evaluation_key: EvaluationKey
    injection_log: tuple[AcceptedCommand, ...]
    # The only order anything after the merge reads.
    merged_log: Log
    g_noisy: Graph
    report: ConstructionReport


@dataclass(frozen=True)
class NoCandidateLeft:
    """No candidate on the backbone could take the cell."""

    report: ConstructionReport


def construct_challenge(
    base: Log,
    pack: LoadedPack,
    config: BenchmarkConfig,
    spec: ChallengeSpec,
    task_seed: int,
) -> Challenge | NoCandidateLeft:
    """The challenge the cell asks for on the base log, if a target fits."""

    _refuse_unbuilt(spec)

    g_base = fold_trace(base.records, pack)
    listed = candidates(base, g_base, pack)
    reasons = {
        candidate: first_refusal(candidate, pack, spec) for candidate in listed
    }
    report = ConstructionReport(
        candidates=len(listed),
        refusals=Counter(
            reason for reason in reasons.values() if reason is not None
        ),
    )

    # Nothing is injected yet, so a kept candidate short of the cell's
    # versions can't be built and is passed over. Candidates are taken in
    # their listed order, so neither the config nor the task seed is read.
    target = next(
        (
            candidate
            for candidate, reason in reasons.items()
            if reason is None and len(candidate.chain) == spec.versions
        ),
        None,
    )
    if target is None:
        return NoCandidateLeft(report)

    return Challenge(
        target_spec=TargetSpec(_selector(target, g_base, pack)),
        evaluation_key=_evaluation_key(target, g_base),
        injection_log=(),
        merged_log=base,
        g_noisy=g_base,
        report=report,
    )


def _refuse_unbuilt(spec: ChallengeSpec) -> None:
    """Raise, naming the axis, for a cell construction can't build yet."""

    unbuilt = (
        ("mode", spec.mode, spec.mode is not Mode.LATEST),
        ("lures", spec.lures, spec.lures > 0),
        ("status", spec.status, spec.status is not Status.ANSWERABLE),
        ("hops", spec.hops, spec.hops > 0),
    )

    for axis, value, refused in unbuilt:
        if refused:
            raise NotImplementedError(f"{axis} = {value} is not built yet")


def _selector(target: Candidate, g_base: Graph, pack: LoadedPack) -> Selector:
    """The target's anchor, read off the graph, and the relation asked."""

    # An anchor part is never extended, so its one value node is its value.
    values = {
        part: g_base.update_chain((target.entity, part))[-1].value
        for part in pack.entity_types[target.type].anchor
    }

    return Selector(Anchor(target.type, values), target.relation)


def _evaluation_key(target: Candidate, g_noisy: Graph) -> EvaluationKey:
    """Gold, the pair's latest value, and the sessions it appears in."""

    # Read off G_noisy, not the candidate's backbone chain, which injected
    # writes on the pair would leave behind.
    (gold,) = g_noisy.latest((target.entity, target.relation))
    sessions = {g_noisy.occurred_in(gold.id), *g_noisy.mentions(gold.id)}

    return EvaluationKey(gold.value, tuple(sorted(sessions)))
