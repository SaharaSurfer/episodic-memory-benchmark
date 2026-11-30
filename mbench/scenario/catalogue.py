from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum, auto
from statistics import median

from mbench.core.folds.graph import EdgeKind, fold_trace
from mbench.core.records.frozen import freeze_fields
from mbench.core.records.log import Log
from mbench.packs.shapes import MUTATE_RECIPES, disabled
from mbench.packs.spec import LoadedIntent, LoadedPack, RecipeBinding
from mbench.scenario.key import ScenarioKey
from mbench.scenario.report import (
    ArcOutcome,
    DropReason,
    GenerationReport,
    GroupRefusal,
    GroupTally,
    SchedulingReason,
    StepRefusal,
)

# One backbone of a batch: what decided it, its base log and its report.
type Scenario = tuple[ScenarioKey, Log, GenerationReport]


@dataclass(frozen=True)
class Spread:
    """How a batch of counts spreads: how many, the least, middle and most."""

    count: int
    min: int
    median: float
    max: int


@dataclass(frozen=True)
class TierLengths:
    """The backbone lengths of one tier's sessions over a batch."""

    lengths: Spread
    # The share of the sessions whose length ended inside the tier's band.
    in_band: float


class Dead(StrEnum):
    """Why a step group never ran in a batch, a stable code."""

    # No dry run of it ever passed, or no binding ever existed to try.
    NEVER_LEGAL = auto()
    # Some dry run passed, but its group never fit what the band had left.
    NEVER_FIT_BAND = auto()
    # It was on the legal list, and the chooser never took it.
    NEVER_CHOSEN = auto()
    # A later group whose arc never got to it while it was due.
    NEVER_REACHED = auto()


@dataclass(frozen=True)
class CatalogueReport:
    """Measures of a batch of backbones, for tuning a pack's behaviour."""

    scenarios: int
    # Per tier, by its position among the tiers.
    lengths: Mapping[int, TierLengths] = field(default_factory=dict)
    # Per tier, its sessions that ended below their band.
    short_sessions: Mapping[int, int] = field(default_factory=dict)
    # Per intent never started, why.
    never_started: Mapping[str, Dead] = field(default_factory=dict)
    # Per (intent, step) of a later step group of an intent that started,
    # why the group never ran.
    never_run: Mapping[tuple[str, int], Dead] = field(default_factory=dict)
    # Per (intent, reason), the start dry runs refused for it.
    refusals: Mapping[tuple[str, GroupRefusal], int] = field(
        default_factory=dict
    )
    # Per arc, the start dry runs refused because the dates couldn't be met.
    date_infeasible_starts: Mapping[str, int] = field(default_factory=dict)
    # Per (intent, step, reason), the due steps dropped for it; those still
    # pending when the scenario ended are in `scenario_ended`.
    dropped: Mapping[tuple[str, int, DropReason], int] = field(
        default_factory=dict
    )
    # Per (intent, step) of a `one_of`, its runs that left out a refused
    # alternative.
    blocked_one_ofs: Mapping[tuple[str, int], int] = field(default_factory=dict)
    # Per (intent, step), the arcs still waiting on it at the scenario's end.
    scenario_ended: Mapping[tuple[str, int], int] = field(default_factory=dict)
    # Per (num_sessions, type, relation), the update chain lengths of its
    # (entity, relation) pairs.
    chain_lengths: Mapping[tuple[int, str, str], Spread] = field(
        default_factory=dict
    )
    # The injection recipes the pack disables per binding type, as no intent
    # makes their shape, in the order the pack's types are declared.
    disabled_recipes: tuple[RecipeBinding, ...] = ()
    # The MUTATE ActionTypes no top-up, lure update or agreeing double
    # disclosure injects, as no intent has a step one may mirror.
    disabled_mutates: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Hold the lines read-only."""

        freeze_fields(self)


def catalogue(batch: Iterable[Scenario], pack: LoadedPack) -> CatalogueReport:
    """The catalogue report of a batch of backbones generated from the pack."""

    scenarios = list(batch)
    if not scenarios:
        # With nothing tried, no intent can be judged dead; the pack's
        # recipes are judged without a backbone.
        return CatalogueReport(
            scenarios=0,
            disabled_recipes=disabled(pack),
            disabled_mutates=pack.disabled_mutates,
        )

    reports = [report for _, _, report in scenarios]
    tallies = _summed_tallies(reports)
    # Every line is held in key order, so equal batches give equal reports.
    refusals = dict(sorted(_summed(r.refusals for r in reports).items()))
    never_started, never_run = _dead(pack, tallies)

    return CatalogueReport(
        scenarios=len(scenarios),
        lengths=_lengths(reports),
        short_sessions=_short_sessions(reports),
        never_started=never_started,
        never_run=never_run,
        refusals=refusals,
        date_infeasible_starts={
            intent: count
            for (intent, reason), count in refusals.items()
            if reason == StepRefusal.DATE_INFEASIBLE
            and _is_arc(pack.intents[intent])
        },
        dropped=_dropped(reports),
        blocked_one_ofs=dict(
            sorted(_summed(r.blocked_one_ofs for r in reports).items())
        ),
        scenario_ended=_scenario_ended(reports),
        chain_lengths=_chain_lengths(scenarios, pack),
        disabled_recipes=disabled(pack),
        disabled_mutates=pack.disabled_mutates,
    )


def _lengths(reports: list[GenerationReport]) -> dict[int, TierLengths]:
    """Per tier, its sessions' lengths and the share inside the band."""

    lengths: defaultdict[int, list[int]] = defaultdict(list)
    in_band: Counter[int] = Counter()

    for report in reports:
        for session in report.sessions:
            lengths[session.tier].append(session.length)
            if session.band.low <= session.length < session.band.high:
                in_band[session.tier] += 1

    return {
        tier: TierLengths(
            _spread(lengths[tier]), in_band[tier] / len(lengths[tier])
        )
        for tier in sorted(lengths)
    }


def _short_sessions(reports: list[GenerationReport]) -> dict[int, int]:
    """Per tier with a session, how many of its sessions ended short."""

    short: Counter[int] = Counter()

    for report in reports:
        for session in report.sessions:
            short[session.tier] += session.shortfall > 0

    return dict(sorted(short.items()))


def _summed_tallies(
    reports: list[GenerationReport],
) -> dict[tuple[str, int], GroupTally]:
    """Per step group tried anywhere in the batch, its tallies summed."""

    tallies: dict[tuple[str, int], GroupTally] = {}

    for report in reports:
        for group, tally in report.step_groups.items():
            total = tallies.get(group, GroupTally())
            tallies[group] = GroupTally(
                tried=total.tried + tally.tried,
                passed=total.passed + tally.passed,
                offered=total.offered + tally.offered,
                ran=total.ran + tally.ran,
            )

    return tallies


def _dead(
    pack: LoadedPack, tallies: Mapping[tuple[str, int], GroupTally]
) -> tuple[dict[str, Dead], dict[tuple[str, int], Dead]]:
    """The intents never started, and later step groups never run, and why."""

    never_started: dict[str, Dead] = {}
    never_run: dict[tuple[str, int], Dead] = {}

    for name in sorted(pack.intents):
        intent = pack.intents[name]
        first, *later = (
            intent.first_step(group) for group in range(len(intent.step_groups))
        )

        start = tallies.get((name, first), GroupTally())
        if not start.ran:
            # Its later groups could never be due, so the start says it all.
            never_started[name] = _why_dead(start, Dead.NEVER_LEGAL)
            continue

        for step in later:
            tally = tallies.get((name, step), GroupTally())
            if not tally.ran:
                never_run[(name, step)] = _why_dead(tally, Dead.NEVER_REACHED)

    return never_started, never_run


def _why_dead(tally: GroupTally, untried: Dead) -> Dead:
    """Why a group that never ran didn't, `untried` if it was never tried."""

    if not tally.tried:
        return untried
    if not tally.passed:
        return Dead.NEVER_LEGAL
    if not tally.offered:
        return Dead.NEVER_FIT_BAND

    return Dead.NEVER_CHOSEN


def _is_arc(intent: LoadedIntent) -> bool:
    """Whether the intent spans sessions: more than one step group."""

    return len(intent.step_groups) > 1


def _dropped(
    reports: list[GenerationReport],
) -> dict[tuple[str, int, DropReason], int]:
    """Per (intent, step, reason), the due steps dropped or skipped."""

    dropped: Counter[tuple[str, int, DropReason]] = Counter(
        (arc_step.intent, arc_step.step, arc_step.reason)
        for report in reports
        for arc_step in report.arc_steps
        # A group skipped for a role its arc never made ends the same way.
        if arc_step.outcome in (ArcOutcome.DROPPED, ArcOutcome.SKIPPED)
        and arc_step.reason is not None
        and arc_step.reason != SchedulingReason.SCENARIO_ENDED
    )

    return dict(sorted(dropped.items()))


def _scenario_ended(
    reports: list[GenerationReport],
) -> dict[tuple[str, int], int]:
    """Per (intent, step), the arcs still waiting on it at the end."""

    ended: Counter[tuple[str, int]] = Counter(
        (arc_step.intent, arc_step.step)
        for report in reports
        for arc_step in report.arc_steps
        if arc_step.reason == SchedulingReason.SCENARIO_ENDED
    )

    return dict(sorted(ended.items()))


def _chain_lengths(
    scenarios: list[Scenario], pack: LoadedPack
) -> dict[tuple[int, str, str], Spread]:
    """Per (num_sessions, type, relation), its pairs' update chain lengths."""

    lengths: defaultdict[tuple[int, str, str], list[int]] = defaultdict(list)

    for key, log, _ in scenarios:
        graph = fold_trace(log.records, pack)
        types = {node.id: node.type for node in graph.entity_nodes()}
        # Each value edge joins an entity to one node of a pair's chain.
        pairs = {
            (edge.source, edge.relation)
            for edge in graph.edges()
            if edge.kind is EdgeKind.VALUE and edge.relation is not None
        }

        for entity, relation in pairs:
            lengths[(key.num_sessions, types[entity], relation)].append(
                graph.versions((entity, relation))
            )

    return {line: _spread(lengths[line]) for line in sorted(lengths)}


def _spread(counts: list[int]) -> Spread:
    """The spread of a non-empty list of counts."""

    return Spread(len(counts), min(counts), float(median(counts)), max(counts))


def _summed[K](counts: Iterable[Mapping[K, int]]) -> Counter[K]:
    """The counts added up per key."""

    total: Counter[K] = Counter()

    for mapping in counts:
        total.update(mapping)

    return total


def render(report: CatalogueReport) -> str:
    """The report as text, one heading per line of it, in a fixed order."""

    sections = [
        (
            "Backbone length per tier",
            [
                f"tier {tier}: {line.lengths.count} sessions, "
                f"{_spread_text(line.lengths)}, "
                f"{line.in_band:.0%} in band"
                for tier, line in report.lengths.items()
            ],
        ),
        ("Intents never started", _dead_lines(report.never_started.items())),
        (
            "Step groups never run",
            _dead_lines(
                (f"{intent} step {step}", why)
                for (intent, step), why in report.never_run.items()
            ),
        ),
        (
            "Refusals per intent and reason",
            [
                f"{intent}, {reason}: {count}"
                for (intent, reason), count in report.refusals.items()
            ],
        ),
        (
            "date_infeasible refusals of arc starts",
            [
                f"{intent}: {count}"
                for intent, count in report.date_infeasible_starts.items()
            ],
        ),
        (
            "Due steps dropped per intent, step and reason",
            [
                f"{intent} step {step}, {reason}: {count}"
                for (intent, step, reason), count in report.dropped.items()
            ],
        ),
        (
            "one_of steps with an alternative blocked",
            [
                f"{intent} step {step}: {count}"
                for (intent, step), count in report.blocked_one_ofs.items()
            ],
        ),
        (
            "Sessions that ended short per tier",
            [
                f"tier {tier}: {count} of {report.lengths[tier].lengths.count}"
                for tier, count in report.short_sessions.items()
            ],
        ),
        (
            "Arcs ended scenario_ended per intent and step",
            [
                f"{intent} step {step}: {count}"
                for (intent, step), count in report.scenario_ended.items()
            ],
        ),
        (
            "Chain lengths per num_sessions level, type and relation",
            [
                f"{level} sessions, {entity_type}.{relation}: "
                f"{spread.count} pairs, {_spread_text(spread)}"
                for (
                    level,
                    entity_type,
                    relation,
                ), spread in report.chain_lengths.items()
            ],
        ),
        (
            "Injection recipes disabled per binding type or MUTATE",
            [
                *(
                    f"{recipe}: {' '.join(binding.names)}"
                    for recipe, binding in report.disabled_recipes
                ),
                *(
                    f"{', '.join(MUTATE_RECIPES)}: {action}"
                    for action in report.disabled_mutates
                ),
            ],
        ),
    ]

    lines = [f"Catalogue report: {report.scenarios} scenarios"]

    for heading, entries in sections:
        lines.append("")
        lines.append(heading)
        lines.extend(f"  {entry}" for entry in entries or ["(none)"])

    return "\n".join(lines) + "\n"


# What each reason a group never ran reads as, in the order they are shown.
_DEAD_TEXT = {
    Dead.NEVER_LEGAL: "never legal",
    Dead.NEVER_FIT_BAND: "never fit a band",
    Dead.NEVER_REACHED: "never reached",
    Dead.NEVER_CHOSEN: "offered, never chosen",
}


def _dead_lines(dead: Iterable[tuple[str, Dead]]) -> list[str]:
    """One line per reason something never ran, naming each that didn't."""

    named: defaultdict[Dead, list[str]] = defaultdict(list)

    for name, why in dead:
        named[why].append(name)

    return [
        f"{text}: {', '.join(sorted(named[why]))}"
        for why, text in _DEAD_TEXT.items()
        if named[why]
    ]


def _spread_text(spread: Spread) -> str:
    """The least, middle and most of a spread, a whole median as a whole."""

    return f"min {spread.min}, median {spread.median:g}, max {spread.max}"
