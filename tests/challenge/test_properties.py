import datetime
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass, fields, is_dataclass
from functools import cache
from itertools import combinations, pairwise

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from mbench.challenge.construction import (
    Challenge,
    NoCandidateLeft,
    SlotPoint,
    construct_challenge,
)
from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.config import Cell
from mbench.core.dates import (
    DateConstraint,
    PlannedStep,
    log_constraints,
    planned_constraints,
)
from mbench.core.folds.graph import Pair, fold_trace
from mbench.core.folds.registry import Registry, fold_world
from mbench.core.legality.predicate import refuse_untrue_disclosure
from mbench.core.legality.replay import replay
from mbench.core.records.commands import MutateCommand, ReadCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import (
    Disclosure,
    InitEvent,
    IntentStep,
    Log,
    Record,
)
from mbench.core.step_groups import boundaries
from mbench.core.values.protocol import UniquenessScope, ValueClass
from mbench.packs.finance import PACK as FINANCE_PACK
from mbench.packs.loader import load
from mbench.packs.spec import LoadedIntentStep, LoadedPack
from mbench.scenario.choosers import Uniform
from mbench.scenario.generate import generate
from mbench.scenario.key import ScenarioKey
from tests.challenge.building import (
    CONFIG,
    FOUR_VERSIONS,
    ONE_VERSION,
    TWO_VERSIONS,
    assert_placement_ran_out,
)
from tests.challenge.writer import (
    CONDITION_UNASKED,
    FOCAL_LENGTH_PACK,
    PACK,
    SERIAL_PACK,
    Writer,
    focal_length_backbone,
    serial_backbone,
)
from tests.core.datings import meets
from tests.packs.base.behaviour import REPAIR_OR_RETIRE
from tests.packs.base.values import SERIALS
from tests.scenario.scripted import SEEDS, UNIFORM_TIERS

# Per axis, the values construction still refuses. A ticket that builds a
# value removes it here; the one that empties this deletes it, its guard and
# construction's refusal together.
NOT_BUILT: Mapping[str, tuple[object, ...]] = {
    "mode": (Mode.DATED,),
    "lures": (1, 2),
    "status": (Status.CONFLICTING, Status.ABSENT),
    "hops": (1,),
}

# Swept cells the finance batch can't build yet, each matched by the values
# it holds, as `{"hops": 1, "lures": 1}`. Empty: four versions are reached
# by top-ups as well as found on the backbone.
NOT_YET_BUILDABLE: tuple[Mapping[str, object], ...] = ()


def _holds(spec: ChallengeSpec, values: Mapping[str, object]) -> bool:
    """Whether the spec holds every value named, one per axis."""

    return all(getattr(spec, axis) == value for axis, value in values.items())


def _not_built(spec: ChallengeSpec) -> bool:
    """Whether the spec holds a value construction still refuses."""

    return any(
        getattr(spec, axis) in values for axis, values in NOT_BUILT.items()
    )


SWEPT: tuple[Cell, ...] = tuple(
    cell for cell in CONFIG.grid.cells() if not _not_built(cell.spec)
)

# The test config's one level, which its tiers split.
FINANCE_KEYS = (0, 1, 2)


@dataclass(frozen=True)
class Case:
    """One built challenge and what it was built from."""

    base: Log
    pack: LoadedPack
    spec: ChallengeSpec
    challenge: Challenge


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


def _held_pair(case: Case) -> Pair:
    """The pair the target spec asks about, found on G_noisy by its anchor."""

    selector = case.challenge.target_spec.selector
    anchor = selector.anchor
    graph = case.challenge.g_noisy
    parts = case.pack.entity_types[anchor.type].anchor

    # At hops 0 the entity named holds the pair.
    (named,) = (
        entity.id
        for entity in graph.entity_nodes()
        if entity.type == anchor.type
        and all(
            (chain := graph.update_chain((entity.id, part)))
            and chain[-1].value == anchor.values[part]
            for part in parts
        )
    )

    return named, selector.relation


def _dates(log: Log) -> list[datetime.date]:
    """The log's session dates, session 1's first, every one written."""

    dates = [log.sessions[index].date for index in sorted(log.sessions)]
    assert all(date is not None for date in dates), dates

    return [date for date in dates if date is not None]


def the_merged_log_replays_clean(case: Case) -> None:
    assert replay(case.challenge.merged_log, case.pack) is None


def the_base_graph_is_contained_in_g_noisy(case: Case) -> None:
    g_base = fold_trace(case.base.records, case.pack)

    assert case.challenge.g_noisy.contains(g_base)


def the_pair_holds_exactly_the_cells_versions(case: Case) -> None:
    pair = _held_pair(case)

    assert case.challenge.g_noisy.versions(pair) == case.spec.versions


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


def _made_in(log: Log) -> Mapping[NodeId, int]:
    """Per entity the log made, the session of its INIT."""

    return {
        record.new_id: record.session
        for record in log.records
        if isinstance(record, InitEvent)
    }


def _mirrored_later_steps(
    case: Case,
) -> Iterator[tuple[int, MutateCommand, LoadedIntentStep]]:
    """Per injection mirroring a later step: its session, command and step."""

    for injection in case.challenge.injection_log:
        mirrored = injection.accepted.intent_step
        command = injection.accepted.command
        assert isinstance(command, MutateCommand)
        if mirrored is not None and mirrored.step > 0:
            step = case.pack.intents[mirrored.intent].steps[mirrored.step]
            yield injection.point.session, command, step


def _injected_etas(case: Case) -> list[DateConstraint]:
    """The ETAs the injections mirror, each from its entity's INIT."""

    log = case.challenge.merged_log
    made = _made_in(log)

    return planned_constraints(
        log,
        [
            PlannedStep(
                step.eta, made[command.referent], session, command.referent
            )
            for session, command, step in _mirrored_later_steps(case)
            if step.eta is not None
        ],
    )


def every_injection_lands_in_its_mirrored_steps_window(case: Case) -> None:
    made = _made_in(case.challenge.merged_log)

    for session, command, step in _mirrored_later_steps(case):
        start = made[command.referent]
        # A later step with no window runs in the session of the one before.
        window = step.window
        if window is None:
            assert session == start
        else:
            assert start + window.min_sessions <= session
            assert session <= start + window.max_sessions


def the_dates_meet_every_constraint(case: Case) -> None:
    log = case.challenge.merged_log
    dates = _dates(log)
    days = [(date - dates[0]).days for date in dates]
    first = CONFIG.challenge.first_date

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
        value = getattr(key, field.name)
        # A tuple's items each on their own, as the spec could hold just one.
        parts = (value, *value) if isinstance(value, tuple) else (value,)

        for part in parts:
            assert (type(part), part) not in held, (field.name, part)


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
    the_merged_log_replays_clean,
    the_base_graph_is_contained_in_g_noisy,
    the_pair_holds_exactly_the_cells_versions,
    every_injected_record_sits_at_a_step_group_boundary,
    the_injections_at_a_point_follow_its_base_records_in_placement_order,
    every_injection_lands_in_its_mirrored_steps_window,
    the_dates_meet_every_constraint,
    every_read_discloses_its_pairs_current_value,
    the_target_spec_holds_no_field_of_the_evaluation_key,
    no_two_entities_share_a_scoped_identifier_in_its_scope,
)


type Built = tuple[Log, Challenge | NoCandidateLeft]


def _built_twice(
    base: Log,
    copy: Log,
    pack: LoadedPack,
    spec: ChallengeSpec,
    task_seed: int,
) -> Challenge | NoCandidateLeft:
    """What the base builds, checked equal to what its copy builds."""

    outcome = construct_challenge(base, pack, CONFIG, spec, task_seed)

    # Equal inputs give equal outputs, ids included: the copy is made apart,
    # the same way.
    again = construct_challenge(copy, pack, CONFIG, spec, task_seed)
    assert outcome == again

    return outcome


def _check(
    base: Log, pack: LoadedPack, spec: ChallengeSpec, challenge: Challenge
) -> None:
    """Run every property on the one built challenge."""

    case = Case(base, pack, spec, challenge)
    for check in PROPERTIES:
        check(case)


@given(seed=SEEDS, cell=st.sampled_from(SWEPT), task_seed=SEEDS)
@settings(max_examples=15, deadline=None)
def test_every_property_holds_on_synthetic_backbones(
    seed: int, cell: Cell, task_seed: int
) -> None:
    key = ScenarioKey(seed, num_sessions=cell.num_sessions)
    base, copy = (
        generate(key, PACK, UNIFORM_TIERS, Uniform())[0] for _ in range(2)
    )

    outcome = _built_twice(base, copy, PACK, cell.spec, task_seed)
    # No candidate left is a legitimate outcome, not a failure.
    assume(isinstance(outcome, Challenge))
    assert isinstance(outcome, Challenge)

    _check(base, PACK, cell.spec, outcome)


@pytest.fixture(scope="module")
def finance() -> LoadedPack:
    """The finance pack, loaded once."""

    return load(FINANCE_PACK)


@pytest.fixture(scope="module")
def finance_batch(finance: LoadedPack) -> Callable[[int, Cell], Built]:
    """What each cell builds on each finance key, made once for the module."""

    # The sweep and the floor read the same builds, so the floor counts what
    # the sweep checked; each key's two backbones serve every cell.
    builds: dict[tuple[int, Cell], Built] = {}

    @cache
    def generated(key: ScenarioKey, copy: int) -> Log:
        # The copy only keys the cache: 0 and 1 are generated apart.
        return generate(key, finance, CONFIG.tiers, Uniform())[0]

    def build_for(seed: int, cell: Cell) -> Built:
        key = ScenarioKey(seed, num_sessions=cell.num_sessions)

        if (seed, cell) not in builds:
            base = generated(key, 0)
            outcome = _built_twice(
                base, generated(key, 1), finance, cell.spec, 0
            )
            builds[seed, cell] = base, outcome

        return builds[seed, cell]

    return build_for


@pytest.mark.parametrize("cell", SWEPT, ids=lambda cell: str(cell.spec))
@pytest.mark.parametrize("seed", FINANCE_KEYS)
def test_every_property_holds_on_finance_backbones(
    finance: LoadedPack,
    finance_batch: Callable[[int, Cell], Built],
    seed: int,
    cell: Cell,
) -> None:
    base, outcome = finance_batch(seed, cell)
    if isinstance(outcome, NoCandidateLeft):
        pytest.skip("no candidate left")

    _check(base, finance, cell.spec, outcome)


@pytest.mark.parametrize(
    "cell",
    [
        cell
        for cell in SWEPT
        if not any(_holds(cell.spec, values) for values in NOT_YET_BUILDABLE)
    ],
    ids=lambda cell: str(cell.spec),
)
def test_every_swept_cell_builds_at_least_once_on_finance(
    finance_batch: Callable[[int, Cell], Built], cell: Cell
) -> None:
    outcomes = [finance_batch(seed, cell)[1] for seed in FINANCE_KEYS]

    assert any(isinstance(outcome, Challenge) for outcome in outcomes)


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


@dataclass(frozen=True)
class ToppedUp:
    """A hand-written backbone every build of the cell tops up."""

    backbone: Callable[[], Log]
    pack: LoadedPack
    spec: ChallengeSpec
    # Top-ups placed one by one may leave the last no session, so a build of
    # more than one may fail at placement; one top-up always finds a point.
    may_run_out: bool = False


# Backbones whose asked pairs are short of the cell, so every build tops one
# up: generated ones seldom do, and a rule of the injection holds on nothing
# without one. Each of the first three puts a point off limits a sweep must
# keep; the fourth takes two top-ups, up to four versions; the last tops up
# scoped identifiers that later installs hold.
TOPPED_UP: tuple[ToppedUp, ...] = (
    ToppedUp(_repaired, CONDITION_UNASKED, TWO_VERSIONS),
    ToppedUp(_read_later, CONDITION_UNASKED, TWO_VERSIONS),
    ToppedUp(_in_step_groups, CONDITION_UNASKED, TWO_VERSIONS),
    ToppedUp(
        _refitted_to_700,
        FOCAL_LENGTH_PACK,
        FOUR_VERSIONS,
        may_run_out=True,
    ),
    ToppedUp(_serial_taken_later, SERIAL_PACK, TWO_VERSIONS),
)
TOPPED_UP_SEEDS = range(10)


@pytest.mark.parametrize(
    "topped_up", TOPPED_UP, ids=lambda case: case.backbone.__name__
)
def test_every_property_holds_on_hand_written_backbones_topped_up(
    topped_up: ToppedUp,
) -> None:
    base = topped_up.backbone()
    built = 0

    for task_seed in TOPPED_UP_SEEDS:
        outcome = _built_twice(
            base,
            topped_up.backbone(),
            topped_up.pack,
            topped_up.spec,
            task_seed,
        )
        if topped_up.may_run_out and isinstance(outcome, NoCandidateLeft):
            assert_placement_ran_out(outcome)
            continue
        assert isinstance(outcome, Challenge), outcome
        assert outcome.injection_log
        built += 1

        _check(base, topped_up.pack, topped_up.spec, outcome)

    assert built


@pytest.mark.parametrize(
    ("axis", "value"),
    [(axis, value) for axis, values in NOT_BUILT.items() for value in values],
    ids=str,
)
def test_every_value_not_built_is_still_refused_naming_its_axis(
    axis: str, value: object
) -> None:
    # Built field by field: the axis is named at run time.
    axes = asdict(ONE_VERSION)
    axes[axis] = value
    spec = ChallengeSpec(**axes)

    # The refusal comes before the base is read, so any base serves.
    with pytest.raises(NotImplementedError, match=axis):
        construct_challenge(Writer().log, PACK, CONFIG, spec, 0)
