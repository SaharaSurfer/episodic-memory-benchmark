import datetime
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass, fields, is_dataclass
from functools import cache
from itertools import pairwise

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from mbench.challenge.construction import (
    Challenge,
    NoCandidateLeft,
    construct_challenge,
)
from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.config import Cell
from mbench.core.dates import log_constraints
from mbench.core.folds.graph import Pair, fold_trace
from mbench.core.legality.replay import replay
from mbench.core.records.log import IntentStep, Log
from mbench.core.step_groups import boundaries
from mbench.packs.finance import PACK as FINANCE_PACK
from mbench.packs.loader import load
from mbench.packs.spec import LoadedPack
from mbench.scenario.choosers import Uniform
from mbench.scenario.generate import generate
from mbench.scenario.key import ScenarioKey
from tests.challenge.building import CONFIG, ONE_VERSION, TWO_VERSIONS
from tests.challenge.writer import CONDITION_UNASKED, PACK, Writer
from tests.core.datings import meets
from tests.packs.base.behaviour import REPAIR_OR_RETIRE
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
# it holds, as `{"hops": 1, "lures": 1}`. Empty: four versions, thought out
# of one top-up's reach, are already on each finance backbone's pairs.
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
        for constraint in log_constraints(log, case.pack)
    )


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


# Every property, each written once as a check of one built case. Each runs
# on the synthetic pack under Hypothesis and on a fixed finance batch; a rule
# that means something in some cells only returns early on the spec.
PROPERTIES: tuple[Callable[[Case], None], ...] = (
    the_merged_log_replays_clean,
    the_base_graph_is_contained_in_g_noisy,
    the_pair_holds_exactly_the_cells_versions,
    every_injected_record_sits_at_a_step_group_boundary,
    the_dates_meet_every_constraint,
    the_target_spec_holds_no_field_of_the_evaluation_key,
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


# Backbones whose one asked pair is a version short of two, so every build
# tops it up: generated ones seldom do, and a rule of the injection holds
# on nothing without one. Each puts a point off limits a sweep must keep.
TOPPED_UP: tuple[Callable[[], Log], ...] = (
    _repaired,
    _read_later,
    _in_step_groups,
)
TOPPED_UP_SEEDS = range(10)


@pytest.mark.parametrize("backbone", TOPPED_UP, ids=lambda f: f.__name__)
def test_every_property_holds_on_hand_written_backbones_topped_up(
    backbone: Callable[[], Log],
) -> None:
    base = backbone()

    for task_seed in TOPPED_UP_SEEDS:
        outcome = _built_twice(
            base, backbone(), CONDITION_UNASKED, TWO_VERSIONS, task_seed
        )
        assert isinstance(outcome, Challenge), outcome
        assert outcome.injection_log

        _check(base, CONDITION_UNASKED, TWO_VERSIONS, outcome)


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
