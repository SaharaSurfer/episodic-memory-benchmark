from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

from mbench.challenge._dates import UndatableLog as UndatableLog
from mbench.challenge._dates import dated, span
from mbench.challenge._merge import Injection, merge
from mbench.challenge._merge import Origin as Origin
from mbench.challenge._merge import Slot as Slot
from mbench.challenge._merge import SlotKind as SlotKind
from mbench.challenge._merge import SlotPoint as SlotPoint
from mbench.challenge._partial_log import Placed
from mbench.challenge._placement import place_top_up
from mbench.challenge._targets import Candidate, candidates, first_refusal
from mbench.challenge._targets import FilterReason as FilterReason
from mbench.challenge.draw import (
    EvidencePosition,
    position_of,
    stratified_order,
)
from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.config import BenchmarkConfig
from mbench.core.folds.graph import Graph, ValueNode, fold_trace
from mbench.core.records.frozen import freeze_fields
from mbench.core.records.log import IntentStep, Log
from mbench.core.records.seeds import fork_stream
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
class Stratum:
    """What the draw balances a task over: its type's relation and third."""

    type: str
    relation: str
    position: EvidencePosition


@dataclass(frozen=True)
class ConstructionReport:
    """What one call logs, whether or not it built a challenge."""

    # Every candidate listed on G_base, kept or refused.
    candidates: int
    refusals: Mapping[FilterReason, int]
    # The kept candidates that already meet the cell with nothing injected.
    no_injection: int
    # The built challenge's, read off G_noisy; None if nothing was built.
    stratum: Stratum | None
    # The days from the first session's date to the last's; None if nothing
    # was built.
    span: int | None
    # Per injected command, in placement order, the intent step it mirrored,
    # numbered as the injection's own instance.
    mirrored: tuple[IntentStep, ...] = ()

    def __post_init__(self) -> None:
        """Hold the refusal counts read-only."""

        freeze_fields(self)


@dataclass(frozen=True)
class Challenge:
    """A target on a backbone, the history it is asked about, and its key."""

    target_spec: TargetSpec
    evaluation_key: EvaluationKey
    # In placement order.
    injection_log: tuple[Injection, ...]
    # The only order anything after the merge reads, every session dated.
    merged_log: Log
    # One per record of the merged log, in its order.
    origins: tuple[Origin, ...]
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
    kept = [
        candidate for candidate, reason in reasons.items() if reason is None
    ]
    refusals = Counter(
        reason for reason in reasons.values() if reason is not None
    )
    no_injection = sum(_needs_no_injection(target, spec) for target in kept)

    # Sessions are numbered from 1, so the highest is the scenario's length.
    sessions = max(base.sessions, default=0)
    order = stratified_order(
        kept,
        lambda target: (target.type, target.relation),
        lambda target: _drawn_position(target, g_base, sessions),
        fork_stream(task_seed, "target"),
    )

    for target in order:
        # A candidate that can't take the cell's versions fails, and the
        # draw goes on.
        placed = _injected(base, pack, target, spec, task_seed)
        if placed is None:
            continue
        injections, merged = placed.injections, placed.merged

        g_noisy = fold_trace(merged.log.records, pack)
        gold = _gold(target, g_noisy)
        stratum = Stratum(
            target.type,
            target.relation,
            position_of(g_noisy.occurred_in(gold.id), sessions),
        )

        # Base and injected records are dated by one rule, once, on the
        # merged log.
        dated_log = dated(
            merged.log,
            pack,
            config.challenge.first_date,
            fork_stream(task_seed, "dates"),
        )

        return Challenge(
            target_spec=TargetSpec(_selector(target, g_noisy, pack)),
            evaluation_key=_evaluation_key(gold, g_noisy),
            injection_log=injections,
            merged_log=dated_log,
            origins=merged.origins,
            g_noisy=g_noisy,
            report=ConstructionReport(
                candidates=len(listed),
                refusals=refusals,
                no_injection=no_injection,
                stratum=stratum,
                span=span(dated_log),
                mirrored=tuple(
                    injection.accepted.intent_step
                    for injection in injections
                    if injection.accepted.intent_step is not None
                ),
            ),
        )

    return NoCandidateLeft(
        ConstructionReport(
            candidates=len(listed),
            refusals=refusals,
            no_injection=no_injection,
            stratum=None,
            span=None,
        )
    )


def _injected(
    base: Log,
    pack: LoadedPack,
    target: Candidate,
    spec: ChallengeSpec,
    task_seed: int,
) -> Placed | None:
    """What the target takes to reach the cell's versions; None if it can't."""

    if _needs_no_injection(target, spec):
        return Placed((), merge(base, ()))

    # One top-up at most is built so far.
    if len(target.chain) + 1 != spec.versions:
        return None

    return place_top_up(base, pack, target, task_seed)


def _needs_no_injection(target: Candidate, spec: ChallengeSpec) -> bool:
    """Whether the backbone already gave the pair the cell's versions."""

    # Lures and status are not built yet, so versions are all a cell needs.
    return len(target.chain) == spec.versions


def _drawn_position(
    target: Candidate, g_base: Graph, sessions: int
) -> EvidencePosition:
    """The third of the session of the pair's latest backbone value."""

    # Top-ups can move gold later, so this only approximates the third
    # the challenge ends up in, which the report carries.
    return position_of(g_base.occurred_in(target.chain[-1].id), sessions)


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


def _selector(target: Candidate, graph: Graph, pack: LoadedPack) -> Selector:
    """The target's anchor, read off the graph, and the relation asked."""

    # An anchor part is never extended, so its one value node is its value.
    values = {
        part: graph.update_chain((target.entity, part))[-1].value
        for part in pack.entity_types[target.type].anchor
    }

    return Selector(Anchor(target.type, values), target.relation)


def _gold(target: Candidate, g_noisy: Graph) -> ValueNode:
    """The pair's latest value node, which the question asks for."""

    # Read off G_noisy, not the candidate's backbone chain, which injected
    # writes on the pair would leave behind.
    (gold,) = g_noisy.latest((target.entity, target.relation))

    return gold


def _evaluation_key(gold: ValueNode, g_noisy: Graph) -> EvaluationKey:
    """Gold's value, and the sessions it appears in."""

    sessions = {g_noisy.occurred_in(gold.id), *g_noisy.mentions(gold.id)}

    return EvaluationKey(gold.value, tuple(sorted(sessions)))
