from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum

from mbench.challenge._dates import span
from mbench.challenge._merge import Injection, SlotKind
from mbench.challenge._refusals import PlacementRefusal
from mbench.challenge._targets import Candidate, FilterReason
from mbench.challenge.draw import EvidencePosition, position_of
from mbench.core.folds.graph import Graph, ValueNode
from mbench.core.records.frozen import freeze_fields
from mbench.core.records.log import IntentStep, Log
from mbench.core.regeneration_log import Level, Outcome, Retry, Stage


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
    # placed, counted by reason.
    placement_refusals: Mapping[PlacementRefusal, int] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        """Hold the counts read-only."""

        freeze_fields(self)


@dataclass(frozen=True)
class Built:
    """The outputs of a built challenge that its report is read off."""

    target: Candidate
    gold: ValueNode
    # In placement order.
    injections: tuple[Injection, ...]
    # The mirrored steps of the injected MUTATEs that leave their arc undone.
    unfinished_arcs: tuple[IntentStep, ...]
    g_noisy: Graph
    dated_log: Log


class Recorder:
    """What one call of challenge construction was told happened."""

    def __init__(self) -> None:
        """Start told nothing."""

        # Per candidate judged, its filter reason, None for a kept one.
        self._judged: Counter[FilterReason | None] = Counter()
        self._no_injection = 0
        self._retries: list[Retry] = []
        self._placement_refusals: Counter[PlacementRefusal] = Counter()

    def judged(self, reason: FilterReason | None) -> None:
        """A candidate the filter judged: refused for the reason, or kept."""

        self._judged[reason] += 1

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

        refusals = Counter(
            {
                reason: count
                for reason, count in self._judged.items()
                if reason is not None
            }
        )

        return ConstructionReport(
            candidates=self._judged.total(),
            refusals=refusals,
            no_injection=self._no_injection,
            stratum=None if built is None else _stratum(built),
            span=None if built is None else span(built.dated_log),
            mirrored=() if built is None else _mirrored(built),
            used_slots={} if built is None else _used_slots(built),
            unfinished_arcs=() if built is None else built.unfinished_arcs,
            retries=tuple(self._retries),
            placement_refusals=Counter(self._placement_refusals),
        )


def _stratum(built: Built) -> Stratum:
    """The built challenge's stratum: gold's third read off G_noisy."""

    # Sessions are numbered from 1, so the highest is the scenario's length.
    sessions = max(built.dated_log.sessions, default=0)
    gold_session = built.g_noisy.occurred_in(built.gold.id)

    return Stratum(
        built.target.holder.type,
        built.target.holder.relation,
        position_of(gold_session, sessions),
    )


def _used_slots(built: Built) -> Mapping[SlotKind, int]:
    """Per kind, how many slots the injections fill."""

    return Counter(injection.slot.kind for injection in built.injections)


def _mirrored(built: Built) -> tuple[IntentStep, ...]:
    """Per injection, in placement order, the intent step it mirrored."""

    return tuple(
        injection.accepted.intent_step
        for injection in built.injections
        if injection.accepted.intent_step is not None
    )
