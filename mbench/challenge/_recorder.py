from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import Enum, StrEnum, auto
from typing import NamedTuple

from mbench.challenge._dates import span
from mbench.challenge._key import EvaluationKey, Provenance
from mbench.challenge._merge import Injection, SlotKind, SlotPoint
from mbench.challenge._placed import ConflictStep, Decoy
from mbench.challenge._refusals import PlacementRefusal, TargetFailure
from mbench.challenge._targets import (
    Candidate,
    FilterReason,
    Lookalike,
)
from mbench.challenge.cue import CueFallback, CueForm
from mbench.challenge.draw import DatedPosition, EvidencePosition
from mbench.core.folds.graph import Graph, Pair, ValueNode
from mbench.core.records.commands import (
    ConflictingDoubleDisclosureCommand,
    ReadCommand,
)
from mbench.core.records.frozen import freeze_fields
from mbench.core.records.log import Disclosure, IntentStep, Log, written_pairs
from mbench.core.regeneration_log import Level, Outcome, Retry, Stage
from mbench.packs.spec import LoadedPack


@dataclass(frozen=True)
class Stratum:
    """What the draw balances a task over: its type's relation and third."""

    type: str
    relation: str
    position: EvidencePosition


@dataclass(frozen=True)
class ReadWindows:
    """A candidate's pair, its backbone READs, and their READ windows."""

    pair: Pair
    reads: int
    windows: int


@dataclass(frozen=True)
class LocalTell:
    """How many writes the end pair of the question and of each lure holds.

    A conflict's two values are one write. Rank, ties and margins follow.
    """

    # H's pair; under absent, the source lure's, which is the same.
    target: int
    # Per counted lure, by creation.
    lures: tuple[int, ...]


class Sealing(StrEnum):
    """What a conflict seals: its pair, or the entity legality reads it on."""

    PAIR = auto()
    ENTITY = auto()


@dataclass(frozen=True)
class DecoyConflict:
    """A decoy conflict placed, and where it sits beside the question."""

    step: ConflictStep
    session: int
    # Whether its session is one the oracle set keeps.
    in_oracle: bool
    sealing: Sealing


@dataclass(frozen=True)
class ConstructionReport:
    """What one call logs, whether or not it built a challenge."""

    # Every candidate listed on G_base, kept or refused.
    candidates: int
    # Every reason, a count of 0 included, so each report has the same ones.
    refusals: Mapping[FilterReason, int]
    # The kept candidates that already meet the cell with nothing injected.
    no_injection: int
    # The built challenge's, read off G_noisy; None if nothing was built.
    stratum: Stratum | None
    # The days from the first session's date to the last's; None if nothing
    # was built.
    span: int | None
    # Where on the chain the built challenge's version asked is: the last
    # under latest; None if nothing was built.
    dated_position: DatedPosition | None
    # Per injected command, in placement order, the intent step it mirrored
    # (a status conflict's two, one per move), numbered as the injection's
    # own instance.
    mirrored: tuple[IntentStep, ...] = ()
    # Per kind, the slots the built challenge's injections fill; empty if
    # nothing was built.
    used_slots: Mapping[SlotKind, int] = field(default_factory=dict)
    # The mirrored steps, in placement order, of the injected MUTATEs that
    # leave the arc they mirror unfinished.
    unfinished_arcs: tuple[IntentStep, ...] = ()
    # In the order they happened; the task builder writes each to the
    # regeneration log with the task.
    retries: tuple[Retry, ...] = ()
    # Every refused placement of an injected step, over every candidate
    # placed and each of its restarts, counted by reason.
    placement_refusals: Mapping[PlacementRefusal, int] = field(
        default_factory=dict
    )
    # Per candidate the draw tried, in its order.
    read_windows: tuple[ReadWindows, ...] = ()
    # Per injected write that follows a backbone READ of its pair in the
    # same session, in merged-log order, the commands between the two; empty
    # if nothing was built.
    read_gaps: tuple[int, ...] = ()
    # The built target's lookalikes, each with its origin, by creation;
    # empty if nothing was built.
    lookalikes: tuple[Lookalike, ...] = ()
    # Per ladder level, how many of the retries were at it; a level never
    # reached is left out.
    ladder_levels: Mapping[Level, int] = field(default_factory=dict)
    # Under dated mode, the built challenge's cue form, and every form that
    # named its session, once each, in the order they are listed; None and
    # empty under latest, or if nothing was built.
    cue_form: CueForm | None = None
    cue_forms: tuple[CueForm, ...] = ()
    # At hops 1, whether the role filter of the built challenge's hop link
    # reads the asked relation; None at hops 0, or if nothing was built.
    hop_filter_reads: bool | None = None
    # Per kind, the slots of the built challenge no decoy took; empty if
    # nothing was built.
    empty_slots: Mapping[SlotKind, int] = field(default_factory=dict)
    # Every decoy the built challenge drew, in the order drawn, with whether
    # a far binding took it.
    decoys: tuple[Decoy, ...] = ()
    # The built challenge's disclosures in its merged log, and how many of
    # them its injections made, whose share of the first is the second's.
    disclosures: int = 0
    injected_disclosures: int = 0
    # Per candidate the draw tried, in its order, how many times its whole
    # placement was run anew.
    restarts: tuple[int, ...] = ()
    # Per injection of the built challenge, in placement order, where in
    # its session it went.
    slot_points: tuple[SlotPoint, ...] = ()
    # Per version on the built challenge's held pair, oldest first, what
    # wrote it; under absent, the source lure's.
    version_origins: tuple[Provenance, ...] = ()
    # Every decoy conflict the built challenge placed, in placement order.
    decoy_conflicts: tuple[DecoyConflict, ...] = ()
    # The built challenge's; None if nothing was built.
    local_tell: LocalTell | None = None
    # Under dated mode, each form ranked above the built cue's that named no
    # cue, with why; empty under latest, or if nothing was built.
    cue_fallbacks: tuple[CueFallback, ...] = ()

    def __post_init__(self) -> None:
        """Hold the counts read-only."""

        freeze_fields(self)

    @property
    def injected_share(self) -> float | None:
        """The injections' share of the disclosures; None if none were made."""

        if not self.disclosures:
            return None

        return self.injected_disclosures / self.disclosures


@dataclass(frozen=True)
class Built:
    """The outputs of a built challenge that its report is read off."""

    target: Candidate
    # What the report shares with evaluation is read off it.
    key: EvaluationKey
    # One node, or a conflict's two, written in one session.
    gold: frozenset[ValueNode]
    # In placement order.
    injections: tuple[Injection, ...]
    # Per kind, the slots no decoy took.
    empty_slots: Mapping[SlotKind, int]
    # Every decoy drawn, in order.
    decoys: tuple[Decoy, ...]
    # The mirrored steps of the injected MUTATEs that leave their arc undone.
    unfinished_arcs: tuple[IntentStep, ...]
    g_noisy: Graph
    g_base: Graph
    dated_log: Log
    # Under dated mode, the forms the cue was drawn among.
    cue_forms: tuple[CueForm, ...]
    pack: LoadedPack


class _GivenUp(NamedTuple):
    """A target given up: its retry's index, and the candidates tried then."""

    retry: int
    tried: int


class Recorder:
    """What one call of challenge construction was told happened."""

    def __init__(self) -> None:
        """Start told nothing."""

        # Per candidate judged, its filter reason, None for a kept one.
        self._judged: Counter[FilterReason | None] = Counter()
        self._no_injection = 0
        self._retries: list[Retry] = []
        self._placement_refusals: Counter[PlacementRefusal] = Counter()
        self._read_windows: list[ReadWindows] = []
        self._given_up: list[_GivenUp] = []
        # Per candidate tried, by its index in the draw, the restarts of its
        # placement.
        self._restarts: Counter[int] = Counter()

    def judged(self, reason: FilterReason | None) -> None:
        """A candidate the filter judged: refused for the reason, or kept."""

        self._judged[reason] += 1

    def tried(self, candidate: Candidate) -> None:
        """A candidate the draw tried to build on, in its order."""

        holder = candidate.holder
        self._read_windows.append(
            ReadWindows(
                (holder.entity, holder.relation),
                len(holder.reads),
                holder.read_windows,
            )
        )

    def target_given_up(self, reason: TargetFailure) -> None:
        """The last candidate tried given up; the next one drawn retries it."""

        # One window record is made per candidate tried.
        self._given_up.append(
            _GivenUp(len(self._retries), len(self._read_windows))
        )
        # Failed until the next candidate is built, which only freezing knows.
        self.retried(Level.TARGET, reason, Outcome.FAILED, changes_content=True)

    def needs_no_injection(self) -> None:
        """A kept candidate that meets the cell with nothing injected."""

        self._no_injection += 1

    def placement_refused(self, reason: PlacementRefusal) -> None:
        """A placement of an injected step refused, for the reason."""

        self._placement_refusals[reason] += 1

    def retried(
        self,
        level: Level,
        reason: Enum,
        outcome: Outcome,
        changes_content: bool,
    ) -> None:
        """A retry of challenge construction, in the order it happened."""

        # A failed placement is the one reason a target is placed anew.
        if reason is TargetFailure.PLACEMENT_FAILED:
            self._restarts[len(self._read_windows) - 1] += 1
        self._retries.append(
            Retry(
                Stage.CHALLENGE_CONSTRUCTION,
                level,
                reason,
                outcome,
                changes_content,
            )
        )

    def freeze(self, built: Built | None) -> ConstructionReport:
        """The report of what was told, and of the challenge if built."""

        refusals = {reason: self._judged[reason] for reason in FilterReason}

        retries = self._settled_retries(any_built=built is not None)

        if built is None:
            return ConstructionReport(
                candidates=self._judged.total(),
                refusals=refusals,
                no_injection=self._no_injection,
                stratum=None,
                span=None,
                dated_position=None,
                retries=retries,
                placement_refusals=Counter(self._placement_refusals),
                read_windows=tuple(self._read_windows),
                ladder_levels=Counter(retry.level for retry in retries),
                restarts=self._restarts_per_candidate(),
            )

        key = built.key
        return ConstructionReport(
            candidates=self._judged.total(),
            refusals=refusals,
            no_injection=self._no_injection,
            stratum=_stratum(built),
            span=span(built.dated_log),
            dated_position=key.covariates.dated_position,
            mirrored=_mirrored(built),
            used_slots=_used_slots(built),
            unfinished_arcs=built.unfinished_arcs,
            retries=retries,
            placement_refusals=Counter(self._placement_refusals),
            read_windows=tuple(self._read_windows),
            read_gaps=_read_gaps(built),
            lookalikes=key.lookalikes,
            ladder_levels=Counter(retry.level for retry in retries),
            cue_form=key.cue_form,
            cue_forms=built.cue_forms,
            hop_filter_reads=key.covariates.hop_filter_reads,
            empty_slots=built.empty_slots,
            decoys=built.decoys,
            disclosures=_disclosures(built.dated_log),
            injected_disclosures=_injected_disclosures(built),
            restarts=self._restarts_per_candidate(),
            slot_points=tuple(
                injection.point for injection in built.injections
            ),
            version_origins=_version_origins(built),
            decoy_conflicts=_decoy_conflicts(built),
            local_tell=_local_tell(built),
            cue_fallbacks=key.cue_fallbacks,
        )

    def _restarts_per_candidate(self) -> tuple[int, ...]:
        """Per candidate tried, in the draw's order, its restarts."""

        # One window record is made per candidate tried.
        return tuple(
            self._restarts[index] for index in range(len(self._read_windows))
        )

    def _settled_retries(self, *, any_built: bool) -> tuple[Retry, ...]:
        """The retries, each given-up target's settled by the next candidate."""

        retries = list(self._retries)
        tried = len(self._read_windows)

        # The last candidate tried is the one built, if any was, so only a
        # target given up just before it was retried with success.
        for given_up in self._given_up:
            if any_built and given_up.tried == tried - 1:
                retries[given_up.retry] = replace(
                    retries[given_up.retry], outcome=Outcome.SUCCEEDED
                )

        return tuple(retries)


def _stratum(built: Built) -> Stratum:
    """The built challenge's stratum: gold's third read off G_noisy."""

    return Stratum(
        built.target.holder.type,
        built.target.holder.relation,
        built.key.covariates.evidence_position,
    )


def _version_origins(built: Built) -> tuple[Provenance, ...]:
    """Per version on the held pair, oldest first, what wrote it."""

    holder = built.target.holder
    base = {node.id for node in built.g_base.value_nodes()}

    return tuple(
        Provenance.BACKBONE if node.id in base else Provenance.INJECTED
        for node in built.g_noisy.update_chain((holder.entity, holder.relation))
    )


def _local_tell(built: Built) -> LocalTell:
    """The writes on the held pair, and on each counted lure's end pair."""

    relation = built.target.holder.relation

    return LocalTell(
        _writes(built.g_noisy, (built.target.holder.entity, relation)),
        tuple(
            _writes(built.g_noisy, (lure.end, relation))
            for lure in built.key.lookalikes
            if lure.lure and lure.end is not None
        ),
    )


def _writes(graph: Graph, pair: Pair) -> int:
    """How many writes the pair took: a conflict's two values in one."""

    # A pair takes one write a session.
    return len(
        {graph.occurred_in(node.id) for node in graph.update_chain(pair)}
    )


def _decoy_conflicts(built: Built) -> tuple[DecoyConflict, ...]:
    """Each decoy conflict placed, with its step, session and seal."""

    # Decoys are placed in the order drawn, so the conflicts placed line up
    # with the decoys drawn as conflicts that took a far binding.
    steps = [
        decoy.step
        for decoy in built.decoys
        if decoy.placed
        and decoy.step is not None
        and decoy.step is not ConflictStep.AGREEING
    ]
    commands = [
        command
        for injection in built.injections
        if injection.decoy is not None
        and isinstance(
            command := injection.accepted.command,
            ConflictingDoubleDisclosureCommand,
        )
    ]
    types = {node.id: node.type for node in built.g_noisy.entity_nodes()}
    reads = built.pack.relations_legality_reads
    oracle = set(built.key.oracle_sessions)

    return tuple(
        DecoyConflict(
            step,
            command.session,
            command.session in oracle,
            Sealing.ENTITY
            if command.relation in reads[types[command.referent]]
            else Sealing.PAIR,
        )
        for step, command in zip(steps, commands, strict=True)
    )


def _used_slots(built: Built) -> Mapping[SlotKind, int]:
    """Per kind, how many slots the injections fill."""

    return Counter(injection.slot.kind for injection in built.injections)


def _disclosures(log: Log) -> int:
    """How many disclosures the log holds."""

    return sum(isinstance(record, Disclosure) for record in log.records)


def _injected_disclosures(built: Built) -> int:
    """How many disclosures the injections made."""

    return sum(
        isinstance(record, Disclosure)
        for injection in built.injections
        for record in injection.accepted.records
    )


def _mirrored(built: Built) -> tuple[IntentStep, ...]:
    """Per injection, in placement order, the intent steps it mirrored."""

    return tuple(
        step for injection in built.injections for step in injection.mirrored
    )


class _LogPosition(NamedTuple):
    """A command's session, and its index among the merged log's commands."""

    session: int
    position: int


def _read_gaps(built: Built) -> tuple[int, ...]:
    """Per injected write after a same-session READ of its pair, the gap."""

    # Compared by identity: the merged log holds the injections' own.
    injected = {id(injection.accepted) for injection in built.injections}
    # Per pair, where its latest READ is. A pair takes one write a session,
    # so none comes between a READ and a write of it in the same session.
    last_read: dict[Pair, _LogPosition] = {}
    gaps: list[int] = []

    for position, accepted in enumerate(built.dated_log.accepted):
        session = accepted.command.session
        for pair in written_pairs(accepted):
            read = last_read.get(pair)
            if (
                id(accepted) in injected
                and read is not None
                and read.session == session
            ):
                gaps.append(position - read.position - 1)

        if isinstance(accepted.command, ReadCommand):
            for record in accepted.records:
                if isinstance(record, Disclosure):
                    pair = (record.entity, record.relation)
                    last_read[pair] = _LogPosition(session, position)

    return tuple(gaps)
