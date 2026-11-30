import functools
from collections.abc import Mapping
from dataclasses import dataclass
from random import Random

from mbench.challenge._absence import Absence as Absence
from mbench.challenge._absence import FalseAnchorRelation as FalseAnchorRelation
from mbench.challenge._absence import LureRelation as LureRelation
from mbench.challenge._absence import absence
from mbench.challenge._anchors import Edit as Edit
from mbench.challenge._anchors import edited
from mbench.challenge._backbone import Backbone
from mbench.challenge._dates import UndatableLog as UndatableLog
from mbench.challenge._dates import dated
from mbench.challenge._ladder import fall_back
from mbench.challenge._merge import Injection as Injection
from mbench.challenge._merge import Origin as Origin
from mbench.challenge._merge import Slot as Slot
from mbench.challenge._merge import SlotKind as SlotKind
from mbench.challenge._merge import SlotPoint as SlotPoint
from mbench.challenge._merge import made
from mbench.challenge._paths import Hop as Hop
from mbench.challenge._placed import ConflictStep as ConflictStep
from mbench.challenge._placed import Decoy as Decoy
from mbench.challenge._placed import Placed
from mbench.challenge._placement import place_injections
from mbench.challenge._recorder import Built
from mbench.challenge._recorder import ConstructionReport as ConstructionReport
from mbench.challenge._recorder import ReadWindows as ReadWindows
from mbench.challenge._recorder import Recorder as Recorder
from mbench.challenge._recorder import Stratum as Stratum
from mbench.challenge._refusals import DecoyFailure as DecoyFailure
from mbench.challenge._refusals import FarHolderFailure as FarHolderFailure
from mbench.challenge._refusals import NearEditFailure as NearEditFailure
from mbench.challenge._refusals import PlacementRefusal as PlacementRefusal
from mbench.challenge._refusals import TargetFailure as TargetFailure
from mbench.challenge._room import Room as Room
from mbench.challenge._targets import Candidate as Candidate
from mbench.challenge._targets import FilterReason as FilterReason
from mbench.challenge._targets import HeldPair as HeldPair
from mbench.challenge._targets import Lookalike as Lookalike
from mbench.challenge._targets import LookalikeOrigin as LookalikeOrigin
from mbench.challenge._targets import candidates as candidates
from mbench.challenge._targets import kept as kept
from mbench.challenge._targets import noisy_lookalikes
from mbench.challenge.cue import CueForm, DatedCue, cue_forms, drawn_cue
from mbench.challenge.draw import (
    EvidencePosition,
    dated_position,
    position_of,
    stratified_order,
    version_asked,
)
from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.config import BenchmarkConfig
from mbench.core.folds.graph import Graph, ValueNode, fold_trace
from mbench.core.recipes import RecipeName as RecipeName
from mbench.core.records.commands import (
    AgreeingDoubleDisclosureCommand,
    MutateCommand,
)
from mbench.core.records.frozen import freeze_fields
from mbench.core.records.ids import NodeId
from mbench.core.records.log import IntentStep, Log
from mbench.core.records.seeds import fork_stream
from mbench.core.regeneration_log import Level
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
    """What a question picks out: the named entity, a path, a relation."""

    anchor: Anchor
    relation: str
    # The links from the named entity to the one holding the value asked;
    # empty where the named entity holds it.
    path: tuple[Hop, ...] = ()


@dataclass(frozen=True)
class TargetSpec:
    """What question formulation reads, and nothing it could infer gold from."""

    selector: Selector
    # Under dated mode, the time the question gives; None under latest.
    cue: DatedCue | None


@dataclass(frozen=True)
class EvaluationKey:
    """What evaluation reads: the answer, and the sessions that hold it."""

    # One value; under conflicting, the set of the two contested; under
    # absent, None.
    gold: ValueClass | frozenset[ValueClass] | None
    # Every session a gold value node was written or re-said in, and the
    # hop link's, in order.
    evidence: tuple[int, ...]
    # Every lookalike of the named entity, with its origin, by creation;
    # under absent, of the source lure.
    lookalikes: tuple[Lookalike, ...] = ()
    # Under absent, what the question's named entity was re-bound from.
    absence: Absence | None = None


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

    # Told what happens as it happens, and read once, below.
    recorder = Recorder()

    # Folded and listed once, for the filter and for every placement on it.
    backbone = Backbone.of(base, pack)
    g_base = backbone.graph
    # Drawn before placement, by position, so dated position is balanced;
    # and before the filter, whose gold row reads it.
    asked = _version_asked(spec, fork_stream(task_seed, "version asked"))
    drawable = kept(
        backbone.listed(spec.hops),
        spec,
        config.challenge,
        asked,
        recorder,
    )
    for target in drawable:
        if _needs_no_injection(target, spec):
            recorder.needs_no_injection()

    # Sessions are numbered from 1, so the highest is the scenario's length.
    sessions = max(base.sessions, default=0)
    perturbation = fork_stream(task_seed, "perturbation")
    # The position reads the version asked, so the order depends on the mode.
    order = stratified_order(
        drawable,
        lambda target: (target.holder.type, target.holder.relation),
        lambda target: _drawn_position(target, g_base, sessions, asked),
        fork_stream(task_seed, "target"),
    )

    for target in order:
        recorder.tried(target)

        # A candidate that can't take the cell's versions fails, and the
        # draw goes on.
        placed = _injected(backbone, target, spec, config, task_seed, recorder)
        if placed is None:
            continue
        injections, merged = placed.injections, placed.merged

        g_noisy = fold_trace(merged.log.records, pack)
        gold = _gold(target, g_noisy, spec, asked)
        lookalikes = noisy_lookalikes(
            target, merged.log, g_noisy, pack, made(injections)
        )

        # Under absent, the history stays the answerable one's, and only
        # the question is re-bound, if some edit of its anchor is legal.
        absent = None
        if spec.status is Status.ABSENT:
            counted = frozenset(
                lookalike.entity for lookalike in lookalikes if lookalike.lure
            )
            absent = absence(
                target, merged.log, g_noisy, pack, counted, perturbation
            )
            if absent is None:
                recorder.target_given_up(TargetFailure.NO_LEGAL_PERTURBATION)
                continue

        # Base and injected records are dated by one rule, once, on the
        # merged log.
        dated_log = dated(
            merged.log,
            injections,
            pack,
            config.challenge.first_date,
            fork_stream(task_seed, "dates"),
        )

        # Drawn on the finished, dated history, so it is checked once. Under
        # absent, it names the session of the source lure's version asked.
        cue = None
        available: tuple[CueForm, ...] = ()
        if spec.mode is Mode.DATED:
            cues = cue_forms(
                dated_log,
                g_noisy,
                pack,
                (target.holder.entity, target.holder.relation),
                gold,
                _barred(target, lookalikes),
            )
            # By first appearance: a session may hold many other events.
            available = tuple(dict.fromkeys(each.form for each in cues))
            cue = drawn_cue(
                cues,
                config.challenge.cue_weights,
                fork_stream(task_seed, "cue"),
            )
            if cue is None:
                recorder.target_given_up(TargetFailure.NO_CUE_FORM)
                continue

        return Challenge(
            target_spec=TargetSpec(
                _selector(target, g_noisy, pack, absent), cue
            ),
            evaluation_key=_evaluation_key(
                target, gold, g_noisy, lookalikes, absent
            ),
            injection_log=injections,
            merged_log=dated_log,
            origins=merged.origins,
            g_noisy=g_noisy,
            report=recorder.freeze(
                Built(
                    target,
                    lookalikes,
                    gold,
                    injections,
                    placed.empty,
                    placed.decoys,
                    _unfinished_arcs(injections, pack),
                    g_noisy,
                    dated_log,
                    dated_position(asked, spec.versions),
                    None if cue is None else cue.form,
                    available,
                )
            ),
        )

    return NoCandidateLeft(recorder.freeze(None))


def _injected(
    backbone: Backbone,
    target: Candidate,
    spec: ChallengeSpec,
    config: BenchmarkConfig,
    task_seed: int,
    recorder: Recorder,
) -> Placed | None:
    """What the target takes to reach the cell; None if it can't."""

    # A target that needs nothing still takes its decoys, in every slot.
    # Nothing placed is undone step by step: a failed placement is thrown
    # away whole and rerun with fresh draws, up to the config's restarts.
    def attempt(restart: int) -> Placed | None:
        """The target's placement, drawn as the restart's."""

        return place_injections(
            backbone,
            target,
            spec,
            config.challenge,
            task_seed,
            restart,
            recorder,
        )

    # Each restart falls back from the attempt before it.
    placed = attempt(0)
    for restart in range(1, 1 + config.challenge.restarts):
        if placed is not None:
            break
        placed = fall_back(
            recorder,
            Level.TARGET,
            TargetFailure.PLACEMENT_FAILED,
            functools.partial(attempt, restart),
        )

    if placed is None:
        recorder.target_given_up(TargetFailure.NO_RESTART_LEFT)

    return placed


def _unfinished_arcs(
    injections: tuple[Injection, ...], pack: LoadedPack
) -> tuple[IntentStep, ...]:
    """The mirrored steps of injected MUTATEs that leave their arc undone."""

    # A MUTATE recipe carries no forced tail, which would write the pair
    # again, so an arc with steps after the one mirrored stays unfinished.
    # An agreeing double disclosure is one MUTATE, stated twice.
    return tuple(
        step
        for injection in injections
        if isinstance(
            injection.accepted.command,
            MutateCommand | AgreeingDoubleDisclosureCommand,
        )
        and (step := injection.accepted.intent_step) is not None
        and step.step < len(pack.intents[step.intent].steps) - 1
    )


def _needs_no_injection(target: Candidate, spec: ChallengeSpec) -> bool:
    """Whether the backbone already gave the pair all the cell asks."""

    # The backbone never writes a conflict, so a conflicting cell always
    # injects one.
    return (
        len(target.holder.chain) == spec.versions
        and len(target.lures) == spec.lures
        and spec.status is not Status.CONFLICTING
    )


def _drawn_position(
    target: Candidate, g_base: Graph, sessions: int, asked: int
) -> EvidencePosition:
    """The third of the version asked's session, or else the latest's."""

    # A top-up lands only after the pair's last write, so the backbone's
    # versions keep their indices on G_noisy. A version a top-up or a
    # conflict will write has no session yet, so the latest backbone value's
    # stands in, which leaves latest cells as they were. A conflicting cell
    # asks the last version, so it is the latest or not yet written. Top-ups
    # can still move gold later, so this approximates the third the
    # challenge ends up in, which the report carries.
    chain = target.holder.chain
    version = chain[asked] if asked < len(chain) else chain[-1]

    return position_of(g_base.occurred_in(version.id), sessions)


def _selector(
    target: Candidate,
    graph: Graph,
    pack: LoadedPack,
    absent: Absence | None,
) -> Selector:
    """The anchor asked, read off the graph, and the relation asked."""

    # An anchor part is never extended, so its one value node is its value.
    values = {
        part: graph.update_chain((target.named, part))[-1].value
        for part in pack.entity_types[target.named_type].anchor
    }
    if absent is not None:
        values = dict(edited(values, absent.edit))

    return Selector(
        Anchor(target.named_type, values), target.holder.relation, target.path
    )


def _barred(
    target: Candidate, lookalikes: tuple[Lookalike, ...]
) -> frozenset[NodeId]:
    """The entities no other event of a cue may name: on a path to a value."""

    # A cue on one of them would point at the answer or at a lure's value:
    # the named entity, the holder, and each lure and the end of its path,
    # which is the lure itself at hops 0. One hop has no entity between.
    lures = {
        entity
        for lookalike in lookalikes
        if lookalike.lure
        for entity in (lookalike.entity, lookalike.end)
        if entity is not None
    }

    return frozenset({target.named, target.holder.entity, *lures})


def _version_asked(spec: ChallengeSpec, stream: Random) -> int:
    """The index on the pair's chain of the version the question asks."""

    # Latest mode asks the last. A conflict is always the chain's last
    # version, so a dated cue under conflicting names its session, and the
    # last before it stands in for it.
    if spec.mode is Mode.LATEST or spec.status is Status.CONFLICTING:
        return spec.versions - 1

    return version_asked(spec.versions, stream)


def _gold(
    target: Candidate, g_noisy: Graph, spec: ChallengeSpec, asked: int
) -> frozenset[ValueNode]:
    """The value nodes the question asks for: the version asked's."""

    # Read off G_noisy, not the candidate's backbone chain, which injected
    # writes on the pair would leave behind.
    pair = (target.holder.entity, target.holder.relation)

    # The conflict's two, in one session, which end the chain.
    if spec.status is Status.CONFLICTING:
        gold = g_noisy.latest(pair)
        assert len(gold) == 2, gold
        return gold

    chain = g_noisy.update_chain(pair)
    assert len(chain) == spec.versions, chain

    return frozenset({chain[asked]})


def _evaluation_key(
    target: Candidate,
    gold: frozenset[ValueNode],
    g_noisy: Graph,
    lookalikes: tuple[Lookalike, ...],
    absent: Absence | None,
) -> EvaluationKey:
    """Gold, its sessions, the named entity's lookalikes, and any absence."""

    # Under absent, the entity asked about doesn't exist, so nothing holds
    # an answer.
    if absent is not None:
        return EvaluationKey(None, (), lookalikes, absent)

    sessions = {
        session
        for node in gold
        for session in (
            g_noisy.occurred_in(node.id),
            *g_noisy.mentions(node.id),
        )
    }
    # A link is disclosed once, by the INIT of the entity it leaves, so a
    # reader finds the holder only through that session.
    if target.path:
        (hop,) = target.path
        owner = hop.owner(target.named, target.holder.entity)
        sessions.add(g_noisy.occurred_in(owner))
    evidence = tuple(sorted(sessions))

    values = frozenset(node.value for node in gold)
    # The conflict's two values; else the one latest version.
    if len(values) > 1:
        return EvaluationKey(values, evidence, lookalikes)
    (value,) = values

    return EvaluationKey(value, evidence, lookalikes)
