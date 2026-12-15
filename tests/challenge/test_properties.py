import datetime
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from functools import cache
from itertools import combinations, pairwise
from typing import cast

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from mbench.challenge.construction import (
    Anchor,
    AskedRelation,
    Challenge,
    FalseAnchorRelation,
    Hop,
    Injection,
    LookalikeOrigin,
    LureRelation,
    NoCandidateLeft,
    SlotKind,
    SlotPoint,
    construct_challenge,
)
from mbench.challenge.cue import CueForm
from mbench.challenge.draw import DatedPosition, dated_position
from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.config import BenchmarkConfig, Cell, load_config
from mbench.core.dates import (
    DateConstraint,
    PlannedStep,
    log_constraints,
    planned_constraints,
)
from mbench.core.folds.graph import Graph, Pair, fold_trace
from mbench.core.folds.registry import Registry, fold_world
from mbench.core.legality.predicate import refuse_untrue_disclosure
from mbench.core.legality.replay import replay
from mbench.core.recipes import RecipeName
from mbench.core.records.commands import (
    AgreeingDoubleDisclosureCommand,
    ConflictingDoubleDisclosureCommand,
    InitCommand,
    MutateCommand,
    ReadCommand,
)
from mbench.core.records.ids import NodeId
from mbench.core.records.log import (
    Disclosure,
    InitEvent,
    IntentStep,
    Log,
    MutateEvent,
    Record,
)
from mbench.core.step_groups import boundaries
from mbench.core.values.contested import Contested
from mbench.core.values.day_offset import DayOffset
from mbench.core.values.protocol import (
    UniquenessScope,
    ValueClass,
    Zone,
    ZonedValueClass,
)
from mbench.packs.spec import (
    Direction,
    LoadedIntent,
    LoadedIntentStep,
    LoadedPack,
    SourceKind,
    owners_speakers,
)
from mbench.scenario.choosers import Uniform
from mbench.scenario.generate import generate
from mbench.scenario.key import ScenarioKey
from mbench.startup import COMMITTED_CONFIG
from tests.challenge.building import (
    CONFIG,
    FOUR_VERSIONS,
    NO_LURE_UPDATES,
    ONE_VERSION,
    TWO_VERSIONS,
    assert_placement_ran_out,
    contests,
    mutate_steps,
    touches,
    writes_per_entity,
)
from tests.challenge.writer import (
    CONDITION_CONFLICT_DECOYS,
    CONDITION_CONTESTABLE,
    CONDITION_UNASKED,
    CONFLICT_DECOYS,
    CONTESTABLE_SERIAL_PACK,
    DECIDED_AFTER_INSTALL,
    DECOY_LOOKALIKE_PACK,
    DECOY_PACK,
    FOCAL_LENGTH_PACK,
    INSTALLED_WITH_A_CAMERA,
    LOOKALIKE_MAGNIFICATION_ASKED,
    LOOKALIKE_PACK,
    MAGNIFICATION_ASKED,
    NEAR_MOUNT_NAMED_CAMERA_MAGNIFICATION_ASKED,
    REPAIRED_AFTER_INSTALL,
    SERIAL_PACK,
    STATUS_CONFLICT_DECOYS,
    TOP_UP_DECOYS,
    UNCONTESTABLE_CONFLICT_DECOYS,
    Writer,
    condition_backbone,
    contestable_scopes,
    focal_length_backbone,
    magnification_backbone,
    named_camera,
    no_lookalike_backbone,
    serial_backbone,
    serial_left_to_contest,
    twin_backbone,
    two_of_three,
)
from tests.core.datings import meets
from tests.packs.base.behaviour import REPAIR_OR_RETIRE
from tests.packs.base.values import A1, SERIALS
from tests.packs.finance.shapes import load_finance
from tests.scenario.scripted import SEEDS, UNIFORM_TIERS

SWEPT: tuple[Cell, ...] = tuple(CONFIG.grid.cells())


# The finance batch covers the committed grid, every cell of it, built under
# the committed config. Three keys at the grid's first level, as many as its
# tiers' cheapest backbones afford; one at each larger level, whose builds
# take ten times as long.
COMMITTED = load_config(COMMITTED_CONFIG)
FINANCE_KEYS = (0, 1, 2)
# Per cell, the scenario seeds the finance batch builds it on.
FINANCE_BATCH: dict[Cell, tuple[int, ...]] = {
    cell: (
        FINANCE_KEYS
        if cell.num_sessions == COMMITTED.grid.num_sessions[0]
        else FINANCE_KEYS[:1]
    )
    for cell in COMMITTED.grid.cells()
}


# An entity's anchor: each part's value.
type AnchorValues = dict[str, ValueClass]


@dataclass(frozen=True)
class Case:
    """One built challenge and what it was built from."""

    base: Log
    pack: LoadedPack
    spec: ChallengeSpec
    challenge: Challenge
    config: BenchmarkConfig


def _reachable(value: object) -> Iterator[object]:
    """The value and everything it holds, through fields and containers."""

    yield value

    if is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            yield from _reachable(getattr(value, field.name))
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _reachable(key)
            yield from _reachable(item)
    elif isinstance(value, tuple | list | set | frozenset):
        for item in value:
            yield from _reachable(item)


def _anchors_of_type(
    case: Case, entity_type: str
) -> dict[NodeId, AnchorValues]:
    """Each entity of the type in G_noisy, with its anchor's values."""

    graph = case.challenge.g_noisy
    parts = case.pack.entity_types[entity_type].anchor

    return {
        entity.id: {
            part: chain[-1].value
            for part in parts
            if (chain := graph.update_chain((entity.id, part)))
        }
        for entity in graph.entity_nodes()
        if entity.type == entity_type
    }


def _named(case: Case) -> NodeId:
    """The entity the target spec names, found on G_noisy by its anchor.

    Under absent, the source lure: the entity named before the re-bind.
    """

    absence = case.challenge.evaluation_key.absence
    if absence is not None:
        return absence.source_lure

    anchor = case.challenge.target_spec.selector.anchor
    asked = dict(anchor.values)
    (named,) = (
        entity
        for entity, theirs in _anchors_of_type(case, anchor.type).items()
        if theirs == asked
    )

    return named


def _hop_ends(graph: Graph, entity: NodeId, hop: Hop) -> list[NodeId]:
    """Every entity one hop from the entity reaches on the graph."""

    if hop.direction is Direction.FORWARD:
        return [
            target
            for (source, link), target in graph.links().items()
            if source == entity and link == hop.link
        ]

    return [
        source
        for (source, link), target in graph.links().items()
        if target == entity and link == hop.link
    ]


def _path_end(graph: Graph, entity: NodeId, path: tuple[Hop, ...]) -> NodeId:
    """The one entity the path reaches from the entity, failing on a fork."""

    for hop in path:
        ends = _hop_ends(graph, entity, hop)
        assert len(ends) == 1, (entity, hop, ends)
        (entity,) = ends

    return entity


def _held_pair(case: Case) -> Pair:
    """The pair the target spec asks about: at its path's end from the named."""

    selector = case.challenge.target_spec.selector
    end = _path_end(case.challenge.g_noisy, _named(case), selector.path)

    return end, selector.relation


def _dates(log: Log) -> list[datetime.date]:
    """The log's session dates, session 1's first, every one written."""

    dates = [log.sessions[index].date for index in sorted(log.sessions)]
    assert all(date is not None for date in dates), dates

    return [date for date in dates if date is not None]


def the_path_walks_the_cells_hops(case: Case) -> None:
    assert len(case.challenge.target_spec.selector.path) == case.spec.hops


def each_hop_is_single_valued_in_g_noisy(case: Case) -> None:
    # Gold is read by walking the path, so each hop must reach one entity.
    path = case.challenge.target_spec.selector.path
    _path_end(case.challenge.g_noisy, _named(case), path)


def _hop_link_sessions(case: Case) -> set[int]:
    """The session each hop link of the path was disclosed in."""

    graph = case.challenge.g_noisy
    entity = _named(case)
    sessions: set[int] = set()

    # A link is disclosed by the INIT of the entity it leaves.
    for hop in case.challenge.target_spec.selector.path:
        end = _path_end(graph, entity, (hop,))
        sessions.add(graph.occurred_in(hop.owner(entity, end)))
        entity = end

    return sessions


def the_link_session_is_the_hop_links_and_evidence_the_union(
    case: Case,
) -> None:
    key = case.challenge.evaluation_key
    link = {key.link_session} - {None}

    # In order, each session once, though a session may be in both parts.
    assert list(key.evidence) == sorted(set(key.evidence))
    assert set(key.evidence) == set(key.gold_sessions) | link
    if case.spec.status is Status.ABSENT:
        return

    assert link == _hop_link_sessions(case)


def the_key_asks_the_held_pairs_type_and_the_selectors_relation(
    case: Case,
) -> None:
    holder, relation = _held_pair(case)

    # Under absent, the pair is found from the source lure, as the build
    # targeted it.
    assert case.challenge.evaluation_key.asked == AskedRelation(
        _type_of(case, holder), relation
    )


def each_hop_names_the_type_it_reaches_and_the_last_hs(case: Case) -> None:
    graph = case.challenge.g_noisy
    selector = case.challenge.target_spec.selector
    entity = _named(case)

    # Under absent, the path walked from the source lure, as the build
    # targeted it.
    for hop in selector.path:
        entity = _path_end(graph, entity, (hop,))
        assert hop.end_type == _type_of(case, entity), hop

    h_type = (
        selector.path[-1].end_type if selector.path else selector.anchor.type
    )
    assert h_type == case.challenge.evaluation_key.asked.type


def the_merged_log_replays_clean(case: Case) -> None:
    assert replay(case.challenge.merged_log, case.pack) is None


def the_base_graph_is_contained_in_g_noisy(case: Case) -> None:
    g_base = fold_trace(case.base.records, case.pack)

    assert case.challenge.g_noisy.contains(g_base)


def the_pair_holds_exactly_the_cells_versions(case: Case) -> None:
    pair = _held_pair(case)
    # G_noisy counts a conflict's two value nodes; the cell's versions don't.
    conflict = 2 if case.spec.status is Status.CONFLICTING else 0

    assert (
        case.challenge.g_noisy.versions(pair) == case.spec.versions + conflict
    )


def a_conflict_is_the_pairs_one_contest(case: Case) -> None:
    found = contests(case.challenge, _held_pair(case))

    # Sealing it is every conflict's, checked for each below.
    assert len(found) == (1 if case.spec.status is Status.CONFLICTING else 0)


def a_conflicts_values_are_new_and_gold_is_their_set(case: Case) -> None:
    if case.spec.status is not Status.CONFLICTING:
        return

    pair = _held_pair(case)
    records = case.challenge.merged_log.records
    (contest,) = contests(case.challenge, pair)
    event, first, second = records[contest : contest + 3]
    assert isinstance(event, MutateEvent)
    assert isinstance(first, Disclosure)
    assert isinstance(second, Disclosure)
    *earlier, _, _ = case.challenge.g_noisy.update_chain(pair)
    sources = [
        case.pack.sources[disclosure.source] for disclosure in (first, second)
    ]
    key = case.challenge.evaluation_key

    assert first.value != second.value
    assert {first.value, second.value}.isdisjoint(
        node.value for node in earlier
    )
    assert sources[0].authority == sources[1].authority
    # One document may state both values; one speaker giving two figures
    # reads as a self-correction.
    assert first.source != second.source or (
        sources[0].kind is SourceKind.DOCUMENT
    )
    assert key.gold == frozenset({first.value, second.value})
    # Neither contested node is said again; the link's session is beside.
    assert key.gold_sessions == (event.session,)
    assert {key.link_session} - {None} == _hop_link_sessions(case)


def _type_of(case: Case, entity: NodeId) -> str:
    """The entity's type, read off G_noisy."""

    (found,) = (
        node.type
        for node in case.challenge.g_noisy.entity_nodes()
        if node.id == entity
    )

    return found


def _acts_on(record: Record, entity: NodeId) -> bool:
    """Whether the record acts on the entity, as sealing reads it."""

    match record:
        case InitEvent():
            return entity == record.new_id or entity in record.links.values()
        case MutateEvent():
            return record.referent == entity
        case Disclosure():
            return record.entity == entity

    return False


def a_status_conflicts_moves_are_unstated_and_share_an_initiator(
    case: Case,
) -> None:
    owners = owners_speakers(case.pack.speakers.values(), case.pack.owner)

    for injection in case.challenge.injection_log:
        command = injection.accepted.command
        if not isinstance(command, ConflictingDoubleDisclosureCommand):
            continue
        entity_type = _type_of(case, command.referent)
        if command.relation != case.pack.entity_types[entity_type].status:
            continue

        *_, before, _, _ = case.challenge.g_noisy.update_chain(
            (command.referent, command.relation)
        )
        first, second = injection.mirrored
        for mirrored, value in ((first, command.a), (second, command.b)):
            # A legal move from the status the conflict found, by a step
            # whose source isn't the owner's speaker and whose initiator is
            # the event's.
            move = case.pack.action_for(
                entity_type, command.relation, (before.value, value)
            )
            assert move is not None, value
            assert any(
                step.action_type == move.name
                and step.initiator == command.initiator
                and (step.source or case.pack.default_sources[step.initiator])
                not in owners
                for step in mutate_steps(case.pack, mirrored)
            ), (mirrored, move.name)


def every_injected_record_sits_at_a_step_group_boundary(case: Case) -> None:
    allowed = boundaries(case.base, case.pack)
    challenge = case.challenge
    # Per session, the base records seen so far, and whether the record
    # before was injected: a run of injected records is placed once.
    seen: Counter[int] = Counter()
    previous_injected = False
    previous_session: int | None = None

    for record, origin in zip(
        challenge.merged_log.records, challenge.origins, strict=True
    ):
        if record.session != previous_session:
            previous_injected = False
        previous_session = record.session

        if origin.slot is None:
            seen[record.session] += 1
            previous_injected = False
            continue

        if not previous_injected:
            after = seen[record.session] - 1
            assert after in allowed.get(record.session, (-1,)), (
                record.session,
                after,
            )
        previous_injected = True


def placement_runs_the_top_ups_then_the_conflict_then_the_lures_then_decoys(
    case: Case,
) -> None:
    pair = _held_pair(case)
    # The stages in the order they are placed in.
    top_up, conflict, lure, decoy = range(4)

    # A decoy is marked with its entry; a conflict is the cell's one double
    # disclosure; a top-up is any other injection on the held pair;
    # everything else is a lure's.
    def stage(injection: Injection) -> int:
        if injection.decoy is not None:
            return decoy
        if injection.slot.kind is SlotKind.DOUBLE_DISCLOSURE:
            return conflict
        if any(touches(record, pair) for record in injection.accepted.records):
            return top_up
        return lure

    stages = [stage(injection) for injection in case.challenge.injection_log]

    assert stages == sorted(stages), stages


def the_injections_at_a_point_follow_its_base_records_in_placement_order(
    case: Case,
) -> None:
    challenge = case.challenge
    expected: dict[SlotPoint, list[Record]] = defaultdict(list)
    for injection in challenge.injection_log:
        expected[injection.point] += injection.accepted.records

    # Per session, the base records seen so far: an injected record found
    # after `after + 1` of them sits at the point (session, after).
    seen: Counter[int] = Counter()
    found: dict[SlotPoint, list[Record]] = defaultdict(list)
    for record, origin in zip(
        challenge.merged_log.records, challenge.origins, strict=True
    ):
        if origin.slot is None:
            seen[record.session] += 1
        else:
            point = SlotPoint(record.session, seen[record.session] - 1)
            found[point].append(record)

    assert found == expected


@dataclass(frozen=True)
class _LaterStep:
    """An injected step mirroring a later step of its intent."""

    session: int
    # The session its window and ETA count from.
    counted_from: int
    step: LoadedIntentStep
    # For a step mirrored alone, the entity it acts on; None for a step of
    # an injected INIT's forced tail, whose ETA the merged log's own bounds
    # hold.
    referent: NodeId | None


def _ran_per_instance(case: Case) -> Mapping[tuple[str, int], dict[int, int]]:
    """Per recipe instance injected, the session each of its steps ran in."""

    ran: dict[tuple[str, int], dict[int, int]] = defaultdict(dict)
    for injection in case.challenge.injection_log:
        # A status conflict mirrors a step per move, both as one injection.
        for mirrored in injection.mirrored:
            started = ran[mirrored.intent, mirrored.instance]
            started.setdefault(mirrored.step, injection.point.session)

    return ran


def _mirrored_later_steps(case: Case) -> Iterator[_LaterStep]:
    """Each injected step mirroring a later step, with where it counts from."""

    ran = _ran_per_instance(case)

    for injection in case.challenge.injection_log:
        command = injection.accepted.command
        session = injection.point.session
        for mirrored in injection.mirrored:
            if mirrored.step == 0:
                continue
            step = case.pack.intents[mirrored.intent].steps[mirrored.step]
            started = ran[mirrored.intent, mirrored.instance]
            # A forced tail's step counts from the injected step before it.
            if 0 in started:
                before = max(n for n in started if n < mirrored.step)
                yield _LaterStep(session, started[before], step, None)
                continue
            # A step mirrored alone counts from the session recorded when it
            # was placed.
            assert isinstance(
                command,
                MutateCommand
                | AgreeingDoubleDisclosureCommand
                | ConflictingDoubleDisclosureCommand,
            )
            assert injection.counted_from is not None
            yield _LaterStep(
                session, injection.counted_from, step, command.referent
            )


def a_lone_step_counts_from_its_entitys_latest_write_when_placed(
    case: Case,
) -> None:
    # Per entity, the session of each write so far: the base's, then each
    # injection's as it is placed, so one placed after a step moves neither
    # its window nor its ETA.
    writes = defaultdict(list, writes_per_entity(case.base.records))
    started: set[int] = set()

    for injection in case.challenge.injection_log:
        command = injection.accepted.command
        session = injection.point.session
        instances = {mirrored.instance for mirrored in injection.mirrored}
        # A step injected alone opens its instance, and is no INIT, whose
        # tail counts from it. So a top-up mirroring a refocus after an
        # install is lone, while the INIT of an injected install and its
        # forced tail's MUTATE, both of one instance, are not: the tail's
        # step counts from the group before it in that instance.
        lone = bool(instances) and not (
            instances & started or isinstance(command, InitCommand)
        )
        started |= instances
        if not lone:
            assert injection.counted_from is None
        else:
            assert isinstance(
                command,
                MutateCommand
                | AgreeingDoubleDisclosureCommand
                | ConflictingDoubleDisclosureCommand,
            )
            assert injection.counted_from == max(
                written
                for written in writes[command.referent]
                if written < session
            )

        for entity, sessions in writes_per_entity(
            injection.accepted.records
        ).items():
            writes[entity].extend(sessions)


def _injected_etas(case: Case) -> list[DateConstraint]:
    """The ETAs of steps mirrored alone, each from its recorded session."""

    return planned_constraints(
        case.challenge.merged_log,
        [
            PlannedStep(
                later.step.eta,
                later.counted_from,
                later.session,
                later.referent,
            )
            for later in _mirrored_later_steps(case)
            if later.step.eta is not None and later.referent is not None
        ],
    )


def every_injection_lands_in_its_mirrored_steps_window(case: Case) -> None:
    for later in _mirrored_later_steps(case):
        start = later.counted_from
        # A later step with no window runs in the session of the one before.
        window = later.step.window
        if window is None:
            assert later.session == start
        else:
            assert start + window.min_sessions <= later.session
            assert later.session <= start + window.max_sessions


def _forced_tail(intent: LoadedIntent) -> tuple[int, ...]:
    """The step groups an arc's first group forces, up to its first option."""

    # As the construction's own rule; `forced_tail` is checked on its own
    # in the pack's tests.
    if len(intent.step_groups) == 1:
        return ()

    return intent.forced_tail(1)


# Which kind of command opened an injected instance.
type _Opener = type[InitCommand] | type[MutateCommand]


def _opened_by(case: Case) -> Mapping[tuple[str, int], _Opener]:
    """Per instance whose first step an INIT or a MUTATE mirrors, which."""

    opened: dict[tuple[str, int], _Opener] = {}
    for injection in case.challenge.injection_log:
        command = injection.accepted.command
        kind: _Opener
        # An agreeing double disclosure is one MUTATE, stated twice.
        if isinstance(command, InitCommand):
            kind = InitCommand
        elif isinstance(
            command, MutateCommand | AgreeingDoubleDisclosureCommand
        ):
            kind = MutateCommand
        else:
            continue
        for mirrored in injection.mirrored:
            if mirrored.step == 0:
                opened[mirrored.intent, mirrored.instance] = kind

    return opened


def every_injected_mutate_opening_a_longer_arc_logs_it_unfinished(
    case: Case,
) -> None:
    # A MUTATE recipe carries no tail, which would write its pair again, so
    # a lone first step of a longer arc is logged as leaving it unfinished.
    for (name, instance), kind in _opened_by(case).items():
        if kind is MutateCommand and len(case.pack.intents[name].steps) > 1:
            first = IntentStep(name, 0, instance)
            assert first in case.challenge.report.unfinished_arcs, first


def every_injected_init_carries_its_forced_tail(case: Case) -> None:
    log = case.challenge.merged_log
    # Sessions are numbered from 1, so the highest is the scenario's length.
    last = max(log.sessions)
    # A MUTATE's arc and a status conflict's moves carry no tail.
    opened = _opened_by(case)

    for (name, instance), started in _ran_per_instance(case).items():
        intent = case.pack.intents[name]
        if opened.get((name, instance)) is not InitCommand:
            continue
        previous = started[0]
        for group in _forced_tail(intent):
            window = intent.steps[intent.first_step(group)].window
            assert window is not None
            ran_in = [
                started[number]
                for number in intent.step_groups[group]
                if number in started
            ]
            # Only a window wholly past the last session leaves it undone.
            if not ran_in:
                assert window.first_session(previous) > last, (name, group)
                break
            previous = ran_in[0]
        else:
            # Nothing after the tail is injected with it.
            tail = {
                number
                for group in (0, *_forced_tail(intent))
                for number in intent.step_groups[group]
            }
            assert set(started) <= tail, (name, sorted(started))


def the_slots_used_stay_within_the_budget(case: Case) -> None:
    numbers = case.config.challenge
    budget = {
        SlotKind.UPDATE: numbers.update_slots,
        SlotKind.INIT: numbers.init_slots,
        SlotKind.DOUBLE_DISCLOSURE: numbers.double_disclosure_slots,
    }
    used = Counter(
        injection.slot.kind for injection in case.challenge.injection_log
    )

    assert case.challenge.report.used_slots == used
    assert all(used[kind] <= budget[kind] for kind in SlotKind)
    # Each slot is filled once.
    slots = [injection.slot for injection in case.challenge.injection_log]
    assert len(set(slots)) == len(slots)


def used_and_empty_slots_fill_the_budget(case: Case) -> None:
    numbers = case.config.challenge
    report = case.challenge.report

    # Every slot the cell doesn't need holds a decoy, or is left empty, so
    # volume doesn't vary with the cell.
    for kind, slots in (
        (SlotKind.UPDATE, numbers.update_slots),
        (SlotKind.INIT, numbers.init_slots),
        (SlotKind.DOUBLE_DISCLOSURE, numbers.double_disclosure_slots),
    ):
        used = report.used_slots.get(kind, 0)
        assert used + report.empty_slots.get(kind, 0) == slots, kind


def _made(injections: Iterable[Injection]) -> set[NodeId]:
    """Every entity the injections made."""

    return {
        record.new_id
        for injection in injections
        for record in injection.accepted.records
        if isinstance(record, InitEvent)
    }


def _decoy_made(case: Case) -> set[NodeId]:
    """Every entity a decoy made."""

    return _made(
        injection
        for injection in case.challenge.injection_log
        if injection.decoy is not None
    )


def _within(graph: Graph, entities: set[NodeId], radius: int) -> set[NodeId]:
    """The entities, and every one within the radius of links, either way."""

    found = set(entities)

    for _ in range(radius):
        found |= {
            other
            for (source, _), target in graph.links().items()
            for one, other in ((source, target), (target, source))
            if one in found
        }

    return found


def _acted_on_or_linked(record: Record) -> set[NodeId]:
    """The entities the record acts on or links to, none it makes."""

    match record:
        case InitEvent():
            return set(record.links.values())
        case MutateEvent():
            return {record.referent}
        case _:
            return set()


def _on_paths(case: Case) -> set[NodeId]:
    """The named entity, the holder, and every lookalike and its end."""

    holder, _ = _held_pair(case)

    return {_named(case), holder} | {
        entity
        for lookalike in case.challenge.evaluation_key.lookalikes
        for entity in (lookalike.entity, lookalike.end)
        if entity is not None
    }


def no_decoy_touches_a_path(case: Case) -> None:
    radius = case.config.challenge.decoy_radius
    near_paths = _within(case.challenge.g_noisy, _on_paths(case), radius)
    made = _decoy_made(case)

    # It acts on and links to nothing within the radius of a path.
    for injection in case.challenge.injection_log:
        if injection.decoy is None:
            continue
        for record in injection.accepted.records:
            touched = _acted_on_or_linked(record) - made
            assert not touched & near_paths, (record, near_paths)


def every_entity_an_injection_made_but_a_lure_is_far(case: Case) -> None:
    on_paths = _on_paths(case)
    # The target's lures are near the named entity by design; a decoy's
    # lure is near only its own far entity, so it is held to this too.
    lures = {
        lookalike.entity
        for lookalike in case.challenge.evaluation_key.lookalikes
        if lookalike.origin is LookalikeOrigin.INJECTED
    }
    made = _made(case.challenge.injection_log)

    # Its anchor is in no near or same zone of a path's, its own aside. No
    # action extends an anchor part, so the entities made hold them all.
    for entity in made - lures:
        entity_type = _type_of(case, entity)
        if not case.pack.entity_types[entity_type].nameable:
            continue
        of_type = _anchors_of_type(case, entity_type)
        for other in (on_paths & of_type.keys()) - {entity}:
            zones = _zones(of_type[entity], of_type[other])
            assert zones is not None
            assert not _near(zones), (entity, other)
            assert not all(zone is Zone.SAME for zone in zones), (entity, other)


def decoys_fill_the_init_then_update_then_double_disclosure_slots(
    case: Case,
) -> None:
    kinds = [decoy.kind for decoy in case.challenge.report.decoys]
    order = (SlotKind.INIT, SlotKind.UPDATE, SlotKind.DOUBLE_DISCLOSURE)

    # An INIT decoy's forced tail may take update slots, which the update
    # decoys then leave it; a decoy conflict seals what it touches.
    assert kinds == sorted(kinds, key=order.index)


def _double_disclosed(injection: Injection) -> tuple[Disclosure, Disclosure]:
    """The double disclosure's two disclosures, in order."""

    _, first, second = injection.accepted.records
    assert isinstance(first, Disclosure)
    assert isinstance(second, Disclosure)

    return first, second


def an_agreeing_double_disclosure_states_one_fresh_value_on_no_status(
    case: Case,
) -> None:
    for injection in case.challenge.injection_log:
        command = injection.accepted.command
        if not isinstance(command, AgreeingDoubleDisclosureCommand):
            continue
        first, second = _double_disclosed(injection)
        pair = (command.referent, first.relation)
        entity_type = _type_of(case, command.referent)
        chain = case.challenge.g_noisy.update_chain(pair)

        # Only ever a decoy, in a double-disclosure slot: two sources state
        # the one value it writes, fresh on its pair, which is no status.
        assert injection.decoy is RecipeName.AGREEING_DECOY
        assert injection.slot.kind is SlotKind.DOUBLE_DISCLOSURE
        assert first.value == second.value == command.value
        assert first.source != second.source
        assert first.relation != case.pack.entity_types[entity_type].status
        assert [node.value for node in chain].count(command.value) == 1


def _seals(record: Record, pair: Pair, whole: bool) -> bool:
    """Whether a conflict on the pair keeps the record off: any act on its
    entity, if the conflict seals it whole, else any touch of the pair."""

    return _acts_on(record, pair[0]) if whole else touches(record, pair)


def every_conflict_seals_its_pair_or_entity(case: Case) -> None:
    records = case.challenge.merged_log.records

    for injection in case.challenge.injection_log:
        command = injection.accepted.command
        if not isinstance(command, ConflictingDoubleDisclosureCommand):
            continue
        assert injection.decoy in (None, RecipeName.CONFLICT)
        pair = (command.referent, command.relation)
        entity_type = _type_of(case, command.referent)
        placed = injection.accepted.records
        event = placed[0]
        at = next(i for i, record in enumerate(records) if record is event)
        end = at + len(placed)
        whole = (
            command.relation in case.pack.relations_legality_reads[entity_type]
        )

        # The event, then its two disclosures, together. Nothing after them
        # touches the pair, or acts on the entity where legality reads the
        # relation; and a later READ in the event's session would resolve
        # it, so it takes a session after every earlier one.
        assert tuple(records[at:end]) == tuple(placed)
        assert not any(_seals(record, pair, whole) for record in records[end:])
        assert all(
            record.session < event.session
            for record in records[:at]
            if _seals(record, pair, whole)
        )


def the_dates_meet_every_constraint(case: Case) -> None:
    log = case.challenge.merged_log
    dates = _dates(log)
    days = [(date - dates[0]).days for date in dates]
    first = case.config.challenge.first_date

    # The idle-range preference is left to the hand-written logs of the
    # dates' tests, whose right gaps are known without working them out.
    assert first.earliest <= dates[0] <= first.latest
    assert all(earlier < later for earlier, later in pairwise(days))
    assert all(
        meets(days, constraint)
        for constraint in [
            *log_constraints(log, case.pack),
            *_injected_etas(case),
        ]
    )


def every_read_discloses_its_pairs_current_value(case: Case) -> None:
    registry = Registry()

    for accepted in case.challenge.merged_log.accepted:
        if isinstance(accepted.command, ReadCommand):
            for record in accepted.records:
                assert isinstance(record, Disclosure)
                # The core's own test of a disclosure: either side of a
                # conflict is current.
                assert refuse_untrue_disclosure(record, registry) is None, (
                    record
                )

        registry = fold_world(accepted.records, case.pack, registry)


def the_target_spec_holds_no_field_of_the_evaluation_key(case: Case) -> None:
    key = case.challenge.evaluation_key
    spec = case.challenge.target_spec
    # Compared by type too: a session's int equals an amount's Decimal.
    held = [(type(item), item) for item in _reachable(spec)]

    for field in fields(key):
        # The form is how question formulation words the cue, so the spec
        # holds it by design; what the key adds is the form's fallbacks.
        if field.name == "cue_form":
            continue
        value = getattr(key, field.name)
        # A tuple's items each on their own, as the spec could hold just one.
        parts = (value, *value) if isinstance(value, tuple) else (value,)

        # A field left None or empty says nothing, so holding None or an
        # empty tuple, a path at hops 0, gives nothing away.
        for part in parts:
            if part is not None and part != ():
                assert (type(part), part) not in held, (field.name, part)


def the_oracle_set_holds_the_evidence_and_no_lure_holds_hs_values(
    case: Case,
) -> None:
    key = case.challenge.evaluation_key

    assert set(key.evidence) <= set(key.oracle_sessions)
    # Every counted lure has its values, and none is one H held.
    lures = {lookalike.entity for lookalike in key.lookalikes if lookalike.lure}
    source = () if key.absence is None else (key.absence.source_lure,)
    assert set(key.lure_values) == lures | set(source)
    # Under absent H holds nothing, so there is nothing to keep apart.
    held = {version.value for version in key.other_versions} | key.golds
    for lure in lures:
        assert held.isdisjoint(key.lure_values[lure])


def the_local_tell_counts_the_cells_versions_and_lures(case: Case) -> None:
    tell = case.challenge.report.local_tell
    assert tell is not None

    # A conflict's two values are one write after the versions.
    conflict = case.spec.status is Status.CONFLICTING
    assert tell.target == case.spec.versions + conflict
    assert len(tell.lures) == case.spec.lures


def the_cue_picks_out_exactly_the_session_of_the_version_asked(
    case: Case,
) -> None:
    cue = case.challenge.target_spec.cue
    if case.spec.mode is not Mode.DATED:
        assert cue is None
        return

    assert cue is not None
    # Under absent, the source lure's pair holds the version asked.
    graph = case.challenge.g_noisy
    held, relation = _held_pair(case)
    (named,) = cue.names(case.challenge.merged_log, graph, held)
    chain = graph.update_chain((held, relation))
    written = [
        index
        for index, node in enumerate(chain)
        if graph.occurred_in(node.id) == named
    ]

    # A pair takes one write a session, but a conflict writes its two halves
    # in one, ending the chain; they stand together as its last version.
    report = case.challenge.report
    if case.spec.status is Status.CONFLICTING:
        assert written == [len(chain) - 2, len(chain) - 1]
        assert report.dated_position is DatedPosition.LAST
    else:
        (asked,) = written
        assert report.dated_position is dated_position(
            asked, case.spec.versions
        )

    if case.spec.status is not Status.ABSENT:
        assert named in case.challenge.evaluation_key.evidence


def _event_entity(case: Case, anchor: Anchor) -> NodeId:
    """The one entity of G_noisy an event cue's anchor could name."""

    # Alike on every part: within its same zone, or equal if unzoned.
    def alike(mine: ValueClass, theirs: ValueClass) -> bool:
        """Whether a Subject could not tell the two values apart."""

        if isinstance(mine, ZonedValueClass):
            return mine.zone(cast(ZonedValueClass, theirs)) is Zone.SAME
        return mine == theirs

    (entity,) = (
        entity
        for entity, theirs in _anchors_of_type(case, anchor.type).items()
        if theirs.keys() == anchor.values.keys()
        and all(
            alike(value, theirs[part]) for part, value in anchor.values.items()
        )
    )

    return entity


def an_event_cue_names_no_lure_nor_contested_write(case: Case) -> None:
    cue = case.challenge.target_spec.cue
    if cue is None or cue.event is None:
        return

    event = cue.event
    graph = case.challenge.g_noisy
    held, _ = _held_pair(case)
    # Each lure and the end of its path; at hops 0, the lure itself.
    lures = {
        entity
        for lookalike in case.challenge.evaluation_key.lookalikes
        if lookalike.lure
        for entity in (lookalike.entity, lookalike.end)
    }

    # An own event's entity is the one the selector names, held by "it";
    # another event's names its entity, which is never the one asked.
    if event.entity is None:
        assert case.spec.status is not Status.CONFLICTING
        entity = held
    else:
        entity = _event_entity(case, event.entity)
        assert entity not in {_named(case), held, *lures}

    # A write sharing its session with another on its pair is a conflict.
    if event.relation is not None:
        (named,) = cue.names(case.challenge.merged_log, graph, held)
        chain = graph.update_chain((entity, event.relation))
        assert [graph.occurred_in(node.id) for node in chain].count(named) == 1


def an_event_cues_anchor_names_the_entity_whose_event_it_is(
    case: Case,
) -> None:
    cue = case.challenge.target_spec.cue
    if cue is None or cue.event is None:
        return

    # An own event names no entity, under every status, absent included:
    # the selector names it.
    event = cue.event
    if cue.form is CueForm.EVENT_OWN:
        assert event.entity is None
        return

    # Another event's anchor names one entity, whole, which made the event
    # in the session the cue names: created it, or wrote the relation.
    assert event.entity is not None
    graph = case.challenge.g_noisy
    entity = _event_entity(case, event.entity)
    assert set(event.entity.values) == set(
        case.pack.entity_types[event.entity.type].anchor
    )
    held, _ = _held_pair(case)
    (session,) = cue.names(case.challenge.merged_log, graph, held)
    if event.relation is None:
        assert graph.occurred_in(entity) == session
    else:
        assert any(
            graph.occurred_in(node.id) == session
            and (event.value is None or node.value == event.value)
            for node in graph.update_chain((entity, event.relation))
        )


def no_own_event_is_offered_on_a_status_or_a_once_relation(
    case: Case,
) -> None:
    # Every status event says the value it writes, and a once relation's
    # value is set when its entity is made: the cue would give the answer,
    # or read oddly. Checked on every form offered, not just the one drawn.
    if CueForm.EVENT_OWN not in case.challenge.report.cue_forms:
        return

    held, relation = _held_pair(case)
    entity_type = _type_of(case, held)
    assert case.pack.entity_types[entity_type].status != relation
    assert case.pack.writers(entity_type, relation)


def the_target_spec_holds_no_node_id(case: Case) -> None:
    spec = case.challenge.target_spec
    graph = case.challenge.g_noisy
    ids = {entity.id for entity in graph.entity_nodes()} | {
        node.id for node in graph.value_nodes()
    }

    # The selector names its entity by anchor, an own event's cue target by
    # "it", another's by anchor: so under absent none holds the source
    # lure's id. An id is a string, so it is found by what it equals.
    assert {
        item
        for item in _reachable(spec)
        if isinstance(item, str) and item in ids
    } == set()


def _zones(mine: AnchorValues, theirs: AnchorValues) -> list[Zone] | None:
    """Each anchor part's zone, seen from the first; None if parts differ."""

    if mine.keys() != theirs.keys():
        return None

    return [
        cast(ZonedValueClass, value).zone(cast(ZonedValueClass, theirs[part]))
        for part, value in mine.items()
    ]


def _near(zones: list[Zone]) -> bool:
    """Whether the zones put one anchor in the other's near zone."""

    return zones.count(Zone.NEAR) == 1 and zones.count(Zone.SAME) == (
        len(zones) - 1
    )


def _relation(
    false_anchor: AnchorValues, lure: AnchorValues
) -> FalseAnchorRelation:
    """How the lure's anchor stands to the false anchor, from their zones."""

    zones = _zones(false_anchor, lure)
    assert zones is not None
    if _near(zones):
        return FalseAnchorRelation.NEAR
    if len(zones) - zones.count(Zone.SAME) == 2:
        return FalseAnchorRelation.TWO_PARTS

    return FalseAnchorRelation.FAR


def an_absent_question_names_no_entity_and_no_uncounted_lookalike(
    case: Case,
) -> None:
    key = case.challenge.evaluation_key
    if case.spec.status is not Status.ABSENT:
        assert key.absence is None
        return

    absence = key.absence
    assert absence is not None
    assert key.gold is None
    assert key.gold_sessions == ()
    assert key.link_session is None
    anchor = case.challenge.target_spec.selector.anchor
    asked = dict(anchor.values)
    of_type = _anchors_of_type(case, anchor.type)
    lures = [lookalike.entity for lookalike in key.lookalikes if lookalike.lure]
    edit = absence.edit

    # One near edit of the source lure's anchor.
    assert asked == {**of_type[absence.source_lure], edit.part: edit.value}
    for entity, theirs in of_type.items():
        zones = _zones(asked, theirs)
        if zones is None:
            continue
        assert zones.count(Zone.SAME) < len(zones), entity
        if _near(zones):
            assert entity == absence.source_lure or entity in lures, entity
    assert absence.lure_relations == tuple(
        LureRelation(lure, _relation(asked, of_type[lure])) for lure in lures
    )


def the_key_lists_exactly_the_cells_lures(case: Case) -> None:
    lookalikes = case.challenge.evaluation_key.lookalikes

    assert sum(lookalike.lure for lookalike in lookalikes) == case.spec.lures


def _held_values(
    graph: Graph, pair: Pair, log: Log
) -> set[ValueClass | datetime.date]:
    """Every value the pair held on the graph, a day offset as its day."""

    # A day offset counts from the session its node occurred in.
    return {
        member.day(_session_date(log, graph.occurred_in(node.id)))
        if isinstance(member, DayOffset)
        else member
        for node in graph.update_chain(pair)
        for member in (
            node.value.members
            if isinstance(node.value, Contested)
            else (node.value,)
        )
    }


def _session_date(log: Log, session: int) -> datetime.date:
    """The session's date in the dated log."""

    date = log.sessions[session].date
    assert date is not None, session

    return date


def a_lookalike_is_a_lure_just_when_it_holds_none_of_the_pairs_values(
    case: Case,
) -> None:
    graph = case.challenge.g_noisy
    log = case.challenge.merged_log
    pair = _held_pair(case)
    holder, relation = pair
    held = _held_values(graph, pair, log)
    path = case.challenge.target_spec.selector.path

    # Read off G_noisy, so a write on the pair that took a lure's value, or
    # left a lookalike none in common, shows; a day offset by its day, so a
    # lure's day is never one the pair holds. A lookalike's path is built
    # like the named entity's, and must end on the holder's type.
    for lookalike in case.challenge.evaluation_key.lookalikes:
        if lookalike.end is None:
            assert not lookalike.lure, lookalike
            continue
        assert _path_end(graph, lookalike.entity, path) == lookalike.end
        theirs = (
            _held_values(graph, (lookalike.end, relation), log)
            if _type_of(case, lookalike.end) == _type_of(case, holder)
            else set()
        )
        assert lookalike.lure == (bool(theirs) and theirs.isdisjoint(held)), (
            lookalike,
            theirs,
            held,
        )


def the_key_lists_every_lookalike_on_g_noisy(case: Case) -> None:
    named = _named(case)
    of_type = _anchors_of_type(
        case, case.challenge.target_spec.selector.anchor.type
    )
    near = {
        entity
        for entity, theirs in of_type.items()
        if entity != named
        and (zones := _zones(of_type[named], theirs)) is not None
        and _near(zones)
    }

    # Found on G_noisy by zones alone, backbone and injected alike, so with
    # the lure flags checked, G_noisy holds exactly the cell's lures.
    assert {
        lookalike.entity
        for lookalike in case.challenge.evaluation_key.lookalikes
    } == near


def each_init_slot_used_holds_an_injected_init(case: Case) -> None:
    used = case.challenge.report.used_slots.get(SlotKind.INIT, 0)
    made = sum(
        isinstance(record, InitEvent)
        for injection in case.challenge.injection_log
        for record in injection.accepted.records
    )

    assert used == made


def no_two_entities_share_a_scoped_identifier_in_its_scope(case: Case) -> None:
    graph = case.challenge.g_noisy
    # Per scoped identifier and its scope (None for the scenario, else the
    # holder's type), each holder with the sessions it held it from and to.
    spans: defaultdict[
        tuple[ValueClass, str | None], list[tuple[NodeId, int, float]]
    ] = defaultdict(list)

    for entity in graph.entity_nodes():
        for relation in case.pack.entity_types[entity.type].relations:
            chain = graph.update_chain((entity.id, relation))
            starts = [graph.occurred_in(node.id) for node in chain]
            # Both halves of a conflict, which either may name the entity.
            for node, start in zip(chain, starts, strict=True):
                value = node.value
                if value.scope is UniquenessScope.NONE:
                    continue
                # Held until the pair's next write: a conflict's other half
                # is of the same session.
                end = min((s for s in starts if s > start), default=math.inf)
                scope = (
                    entity.type if value.scope is UniquenessScope.TYPE else None
                )
                spans[(value, scope)].append((entity.id, start, end))

    # A value freed by one entity may go to another, but never while held.
    for key, held in spans.items():
        for (one, start, end), (other, other_start, other_end) in combinations(
            held, 2
        ):
            if one != other:
                assert end <= other_start or other_end <= start, (key, held)


# Every property, each written once as a check of one built case. Each runs
# on the synthetic pack under Hypothesis and on a fixed finance batch; a rule
# that means something in some cells only returns early on the spec.
PROPERTIES: tuple[Callable[[Case], None], ...] = (
    the_path_walks_the_cells_hops,
    each_hop_is_single_valued_in_g_noisy,
    the_link_session_is_the_hop_links_and_evidence_the_union,
    the_key_asks_the_held_pairs_type_and_the_selectors_relation,
    each_hop_names_the_type_it_reaches_and_the_last_hs,
    the_merged_log_replays_clean,
    the_base_graph_is_contained_in_g_noisy,
    the_pair_holds_exactly_the_cells_versions,
    a_conflict_is_the_pairs_one_contest,
    a_conflicts_values_are_new_and_gold_is_their_set,
    a_status_conflicts_moves_are_unstated_and_share_an_initiator,
    every_injected_record_sits_at_a_step_group_boundary,
    the_injections_at_a_point_follow_its_base_records_in_placement_order,
    placement_runs_the_top_ups_then_the_conflict_then_the_lures_then_decoys,
    every_injection_lands_in_its_mirrored_steps_window,
    a_lone_step_counts_from_its_entitys_latest_write_when_placed,
    every_injected_init_carries_its_forced_tail,
    every_injected_mutate_opening_a_longer_arc_logs_it_unfinished,
    the_slots_used_stay_within_the_budget,
    used_and_empty_slots_fill_the_budget,
    no_decoy_touches_a_path,
    every_entity_an_injection_made_but_a_lure_is_far,
    decoys_fill_the_init_then_update_then_double_disclosure_slots,
    an_agreeing_double_disclosure_states_one_fresh_value_on_no_status,
    every_conflict_seals_its_pair_or_entity,
    the_dates_meet_every_constraint,
    every_read_discloses_its_pairs_current_value,
    the_target_spec_holds_no_field_of_the_evaluation_key,
    the_oracle_set_holds_the_evidence_and_no_lure_holds_hs_values,
    the_local_tell_counts_the_cells_versions_and_lures,
    the_cue_picks_out_exactly_the_session_of_the_version_asked,
    an_event_cue_names_no_lure_nor_contested_write,
    an_event_cues_anchor_names_the_entity_whose_event_it_is,
    no_own_event_is_offered_on_a_status_or_a_once_relation,
    the_target_spec_holds_no_node_id,
    no_two_entities_share_a_scoped_identifier_in_its_scope,
    the_key_lists_exactly_the_cells_lures,
    a_lookalike_is_a_lure_just_when_it_holds_none_of_the_pairs_values,
    the_key_lists_every_lookalike_on_g_noisy,
    each_init_slot_used_holds_an_injected_init,
    an_absent_question_names_no_entity_and_no_uncounted_lookalike,
)


def _built_twice(
    base: Log,
    copy: Log,
    pack: LoadedPack,
    spec: ChallengeSpec,
    task_seed: int,
    config: BenchmarkConfig = CONFIG,
) -> Challenge | NoCandidateLeft:
    """What the base builds, checked equal to what its copy builds."""

    outcome = construct_challenge(base, pack, config, spec, task_seed)

    # Equal inputs give equal outputs, ids included: the copy is made apart,
    # the same way.
    again = construct_challenge(copy, pack, config, spec, task_seed)
    assert outcome == again

    return outcome


def _check(
    base: Log,
    pack: LoadedPack,
    spec: ChallengeSpec,
    challenge: Challenge,
    config: BenchmarkConfig = CONFIG,
) -> None:
    """Run every property on the one built challenge."""

    # Built by `_built_twice`, under the config given it.
    case = Case(base, pack, spec, challenge, config)
    for check in PROPERTIES:
        check(case)


# The synthetic pack builds answerable cells without lures only. Its owner
# states every act that changes a value, and a telescope's status has one
# unstated move to a status it never held, so no conflict builds on it. No
# two of its mount codes look alike, so it has no lure and no anchor an
# absent question could be re-bound to, or lure injected. The hand-written
# backbones hold the other cells to the properties. So does the finance
# sweep, whose lures are injected.
SWEPT_SYNTHETIC: tuple[Cell, ...] = tuple(
    cell
    for cell in SWEPT
    if cell.spec.status is Status.ANSWERABLE and cell.spec.lures == 0
)


@given(seed=SEEDS, cell=st.sampled_from(SWEPT_SYNTHETIC), task_seed=SEEDS)
# Twice the 15 the latest cells had alone, now dated cells share them.
@settings(max_examples=30, deadline=None)
def test_every_property_holds_on_synthetic_backbones(
    seed: int, cell: Cell, task_seed: int
) -> None:
    key = ScenarioKey(seed, num_sessions=cell.num_sessions)
    base, copy = (
        generate(key, DECOY_PACK, UNIFORM_TIERS, Uniform())[0] for _ in range(2)
    )

    outcome = _built_twice(base, copy, DECOY_PACK, cell.spec, task_seed)
    # No candidate left is a legitimate outcome, not a failure.
    assume(isinstance(outcome, Challenge))
    assert isinstance(outcome, Challenge)

    _check(base, DECOY_PACK, cell.spec, outcome)


@pytest.fixture(scope="module")
def finance() -> LoadedPack:
    """The finance pack, loaded once."""

    return load_finance()


@pytest.fixture(scope="module")
def backbone_for(finance: LoadedPack) -> Callable[[ScenarioKey, int], Log]:
    """Each finance backbone, generated once for the module's cells."""

    # Each key's two backbones serve every cell of its level.
    @cache
    def generate_for(key: ScenarioKey, copy: int) -> Log:
        # The copy only keys the cache: 0 and 1 are generated apart.
        return generate(key, finance, COMMITTED.tiers, Uniform())[0]

    return generate_for


# One test per cell, so a worker builds each of its keys once: the floor and
# the properties read the same builds. The larger levels are `slow`, which
# the gate leaves out and `-m slow` runs alone.
@pytest.mark.parametrize(
    "cell",
    [
        pytest.param(
            cell,
            id=f"{cell.num_sessions} {cell.spec}",
            marks=(
                ()
                if cell.num_sessions == COMMITTED.grid.num_sessions[0]
                else pytest.mark.slow
            ),
        )
        for cell in FINANCE_BATCH
    ],
)
def test_every_grid_cell_builds_on_finance_and_every_property_holds(
    finance: LoadedPack,
    backbone_for: Callable[[ScenarioKey, int], Log],
    cell: Cell,
) -> None:
    built = 0

    for seed in FINANCE_BATCH[cell]:
        key = ScenarioKey(seed, num_sessions=cell.num_sessions)
        base = backbone_for(key, 0)
        outcome = _built_twice(
            base, backbone_for(key, 1), finance, cell.spec, 0, COMMITTED
        )
        # No candidate left is a legitimate outcome, not a failure.
        if isinstance(outcome, Challenge):
            _check(base, finance, cell.spec, outcome, COMMITTED)
            built += 1

    # The floor: the sweep can't pass by building nothing.
    assert built > 0


def _repaired() -> Log:
    """A telescope set in session 1, given a camera, then repaired."""

    writer = Writer()
    scope = writer.install(1)
    writer.attach(scope, 2)
    writer.repair(scope, 3)

    return writer.log


def _read_later() -> Log:
    """A telescope whose values the logbook re-states in session 3."""

    writer = Writer()
    scope = writer.install(1)
    writer.attach(scope, 2)
    writer.read(scope, 3)

    return writer.log


def _in_step_groups() -> Log:
    """A telescope repaired, then returned and given a camera in one group."""

    writer = Writer()
    scope = writer.install(1)
    decision = IntentStep(REPAIR_OR_RETIRE.name, 1, 1)
    writer.repair(scope, 2, IntentStep(REPAIR_OR_RETIRE.name, 0, 1))
    writer.bring_back(scope, 3, decision)
    writer.attach(scope, 3, decision)

    return writer.log


def _refitted_to_700() -> Log:
    """A telescope refitted to 700 mm, with six later sessions to top it up."""

    base, _ = focal_length_backbone(700)

    return base


def _serial_taken_later() -> Log:
    """A telescope at S1; two at S2 and S3 installed later, then read."""

    _, s2, s3, *_ = SERIALS

    return serial_backbone((), (s2, s3))


def _contested_after_a_read() -> Log:
    """A telescope read in session 2, then three sessions to contest it in."""

    return magnification_backbone(read_in=2)[0]


def _serial_left_to_contest() -> Log:
    """A telescope at S1 beside one holding S5, then five sessions."""

    return serial_left_to_contest()[0]


def _condition_left_to_contest() -> Log:
    """A telescope observing, with four sessions to contest it in."""

    return condition_backbone(CONDITION_CONTESTABLE)[0]


def _contested_after_a_camera() -> Log:
    """A telescope given a camera in session 3, then two sessions."""

    return condition_backbone(CONDITION_CONTESTABLE, attached_in=3)[0]


def _lures_topped_up() -> Log:
    """Two lookalike telescopes, each the other's lure, and room to top up."""

    return twin_backbone(room=True)[0]


def _camera_named_on_a1() -> Log:
    """A P1 camera on a low telescope at A1, a code with near ones."""

    return named_camera(NEAR_MOUNT_NAMED_CAMERA_MAGNIFICATION_ASKED, mount=A1)


def _no_lookalike() -> Log:
    """A telescope at A1 with no lookalike, beside one no top-up fits."""

    return no_lookalike_backbone()[0]


def _no_lookalike_installed_with_a_camera() -> Log:
    """As `_no_lookalike`, where every install forces a camera after it."""

    return no_lookalike_backbone(INSTALLED_WITH_A_CAMERA)[0]


def _no_lookalike_decided_after_install() -> Log:
    """As `_no_lookalike`, where every install forces a decision after it."""

    return no_lookalike_backbone(DECIDED_AFTER_INSTALL)[0]


def _no_lookalike_repaired_after_install() -> Log:
    """As `_no_lookalike`, longer, every install forcing a repair and return."""

    return no_lookalike_backbone(REPAIRED_AFTER_INSTALL, last=8)[0]


def _magnifications_contested() -> Log:
    """Three telescopes far apart, whose far magnifications may be contested."""

    return contestable_scopes(CONFLICT_DECOYS)


def _conditions_contested() -> Log:
    """As `_magnifications_contested`, their conditions instead."""

    return contestable_scopes(STATUS_CONFLICT_DECOYS)


def _condition_asked_magnifications_contested() -> Log:
    """As `_magnifications_contested`, asking the condition."""

    return contestable_scopes(CONDITION_CONFLICT_DECOYS)


def _nothing_contested() -> Log:
    """As `_magnifications_contested`, the owner stating every change."""

    return contestable_scopes(UNCONTESTABLE_CONFLICT_DECOYS)


@dataclass(frozen=True)
class Injected:
    """A hand-written backbone every build of the cell injects into."""

    backbone: Callable[[], Log]
    pack: LoadedPack
    spec: ChallengeSpec
    # A lure drawn among near edits, with its tail, may find no point, so a
    # build with lures may fail at placement. Each of the target's own
    # writes keeps room for those after it, so on these backbones they
    # never run out.
    may_run_out: bool = False
    config: BenchmarkConfig = CONFIG


# Backbones whose asked pairs are short of the cell, so every build injects
# into one: generated ones seldom do, and a rule of the injection holds on
# nothing without one. Each of the first three puts a point off limits a
# sweep must keep; the fourth takes two top-ups, up to four versions; the
# fifth tops up scoped identifiers that later installs hold. The next two
# are contested: after a READ, and after a top-up, by the serials left. The
# last two contest a status, which seals the entity: on its own, and after
# a camera's INIT that touches the entity but not the pair. The next tops
# up a pair beside its lure, whose values the top-up must keep off. The next
# inject lures: the cell's two where the backbone made none, after a top-up,
# beside a backbone lure, and under absent. The next three inject lures with
# forced tails: a camera each, a drawn decision each after a top-up, and a
# repair then its return. The next injects a lure at hops 1 on a fresh
# holder, whose mount code may look like the held one's. The next three
# fill the slots the cell leaves with decoys: beside a top-up, beside two
# lures, and where one decoy is placed and every later one fails. The next
# five fill double-disclosure slots: with conflicts on the asked relation,
# beside the cell's own conflict, on an asked status, which seals the
# entity, on another far pair, and with agreeing double disclosures. The
# last three are asked dated.
INJECTED: tuple[Injected, ...] = (
    Injected(_repaired, CONDITION_UNASKED, TWO_VERSIONS),
    Injected(_read_later, CONDITION_UNASKED, TWO_VERSIONS),
    Injected(_in_step_groups, CONDITION_UNASKED, TWO_VERSIONS),
    Injected(
        _refitted_to_700,
        FOCAL_LENGTH_PACK,
        FOUR_VERSIONS,
    ),
    Injected(_serial_taken_later, SERIAL_PACK, TWO_VERSIONS),
    Injected(
        _contested_after_a_read,
        MAGNIFICATION_ASKED,
        replace(ONE_VERSION, status=Status.CONFLICTING),
    ),
    Injected(
        _serial_left_to_contest,
        CONTESTABLE_SERIAL_PACK,
        replace(TWO_VERSIONS, status=Status.CONFLICTING),
    ),
    Injected(
        _condition_left_to_contest,
        CONDITION_CONTESTABLE,
        replace(ONE_VERSION, status=Status.CONFLICTING),
    ),
    Injected(
        _contested_after_a_camera,
        CONDITION_CONTESTABLE,
        replace(ONE_VERSION, status=Status.CONFLICTING),
    ),
    Injected(_lures_topped_up, LOOKALIKE_PACK, replace(TWO_VERSIONS, lures=1)),
    Injected(
        _lures_topped_up,
        LOOKALIKE_PACK,
        replace(TWO_VERSIONS, lures=1, status=Status.ABSENT),
    ),
    Injected(
        _no_lookalike,
        LOOKALIKE_MAGNIFICATION_ASKED,
        replace(ONE_VERSION, lures=2),
    ),
    # The pair holds two of three magnifications and the lure the third,
    # so no lure is updated: an update would have no value left for it.
    Injected(
        _no_lookalike,
        LOOKALIKE_MAGNIFICATION_ASKED,
        replace(TWO_VERSIONS, lures=1),
        config=NO_LURE_UPDATES,
    ),
    Injected(_lures_topped_up, LOOKALIKE_PACK, replace(ONE_VERSION, lures=2)),
    Injected(
        _no_lookalike,
        LOOKALIKE_MAGNIFICATION_ASKED,
        replace(ONE_VERSION, lures=1, status=Status.ABSENT),
    ),
    # A lure drawn an update and built, twice, in the last session leaves
    # the update no session.
    Injected(
        _no_lookalike_installed_with_a_camera,
        INSTALLED_WITH_A_CAMERA,
        replace(ONE_VERSION, lures=2),
        may_run_out=True,
    ),
    Injected(
        _no_lookalike_decided_after_install,
        DECIDED_AFTER_INSTALL,
        replace(TWO_VERSIONS, lures=2),
        may_run_out=True,
    ),
    Injected(
        _no_lookalike_repaired_after_install,
        REPAIRED_AFTER_INSTALL,
        replace(ONE_VERSION, lures=1),
    ),
    Injected(
        _camera_named_on_a1,
        NEAR_MOUNT_NAMED_CAMERA_MAGNIFICATION_ASKED,
        replace(ONE_VERSION, hops=1, lures=1),
    ),
    Injected(_repaired, DECOY_PACK, TWO_VERSIONS),
    Injected(
        _lures_topped_up, DECOY_LOOKALIKE_PACK, replace(ONE_VERSION, lures=2)
    ),
    Injected(two_of_three, TOP_UP_DECOYS, TWO_VERSIONS),
    Injected(_magnifications_contested, CONFLICT_DECOYS, ONE_VERSION),
    Injected(
        _magnifications_contested,
        CONFLICT_DECOYS,
        replace(ONE_VERSION, status=Status.CONFLICTING),
    ),
    Injected(_conditions_contested, STATUS_CONFLICT_DECOYS, ONE_VERSION),
    Injected(
        _condition_asked_magnifications_contested,
        CONDITION_CONFLICT_DECOYS,
        ONE_VERSION,
    ),
    Injected(_nothing_contested, UNCONTESTABLE_CONFLICT_DECOYS, ONE_VERSION),
    # Asked dated: a version topped up, a conflict's session, and the
    # source lure's version under absent.
    Injected(
        _refitted_to_700,
        FOCAL_LENGTH_PACK,
        replace(FOUR_VERSIONS, mode=Mode.DATED),
    ),
    Injected(
        _contested_after_a_read,
        MAGNIFICATION_ASKED,
        replace(ONE_VERSION, mode=Mode.DATED, status=Status.CONFLICTING),
    ),
    Injected(
        _lures_topped_up,
        LOOKALIKE_PACK,
        replace(TWO_VERSIONS, mode=Mode.DATED, lures=1, status=Status.ABSENT),
    ),
)
INJECTED_SEEDS = range(10)


@pytest.mark.parametrize(
    "injected",
    INJECTED,
    ids=lambda case: (
        f"{case.backbone.__name__}-{case.spec.status}-{case.spec.mode}"
        f"-v{case.spec.versions}-l{case.spec.lures}"
        + ("-decoys" if case.pack.decoy_mix else "")
    ),
)
def test_every_property_holds_on_hand_written_backbones_injected_into(
    injected: Injected,
) -> None:
    base = injected.backbone()
    built = 0

    for task_seed in INJECTED_SEEDS:
        outcome = _built_twice(
            base,
            injected.backbone(),
            injected.pack,
            injected.spec,
            task_seed,
            injected.config,
        )
        if injected.may_run_out and isinstance(outcome, NoCandidateLeft):
            assert_placement_ran_out(outcome)
            continue
        assert isinstance(outcome, Challenge), outcome
        assert outcome.injection_log
        built += 1

        _check(base, injected.pack, injected.spec, outcome, injected.config)

    assert built
