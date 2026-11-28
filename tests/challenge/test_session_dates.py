import datetime
from collections.abc import Sequence
from dataclasses import replace
from itertools import pairwise

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from mbench.challenge.construction import (
    Challenge,
    UndatableLog,
    construct_challenge,
)
from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.config import (
    BenchmarkConfig,
    DateRange,
    parse_config,
)
from mbench.core.dates import log_constraints
from mbench.core.records.log import IntentStep, Log
from mbench.packs.finance import PACK as FINANCE_PACK
from mbench.packs.loader import load
from mbench.packs.spec import LoadedPack
from mbench.scenario.choosers import Uniform
from mbench.scenario.generate import generate
from mbench.scenario.key import ScenarioKey
from tests.benchmark_config import SMALL
from tests.challenge.writer import PACK, Writer
from tests.core.datings import meets
from tests.packs.base.behaviour import (
    INSTALL_AND_ATTACH,
    INSTALL_AND_REFOCUS,
    REPAIR_AND_RETURN,
    with_idle_range,
)
from tests.packs.base.pack import BASE_PACK
from tests.packs.base.values import HIGH
from tests.scenario.scripted import SEEDS, UNIFORM_TIERS

CONFIG = parse_config(SMALL)
FIRST_DATES = CONFIG.challenge.first_date

# Every relation of an installed telescope holds one value, so a cell of
# one version always finds a target.
ONE_VERSION = ChallengeSpec(
    versions=1, mode=Mode.LATEST, lures=0, status=Status.ANSWERABLE, hops=0
)

TASK_SEEDS = range(20)


def _built(
    base: Log,
    pack: LoadedPack = PACK,
    task_seed: int = 0,
    config: BenchmarkConfig = CONFIG,
) -> Challenge:
    """The one-version challenge on the base log, failing if none is."""

    outcome = construct_challenge(base, pack, config, ONE_VERSION, task_seed)
    assert isinstance(outcome, Challenge), outcome

    return outcome


def _dates(challenge: Challenge) -> list[datetime.date]:
    """The merged log's session dates, session 1's first."""

    sessions = challenge.merged_log.sessions
    dates = [sessions[index].date for index in sorted(sessions)]
    assert all(date is not None for date in dates), dates

    return [date for date in dates if date is not None]


def _days(dates: Sequence[datetime.date]) -> list[int]:
    """Each date as days after the first."""

    return [(date - dates[0]).days for date in dates]


def _gaps(dates: Sequence[datetime.date]) -> list[int]:
    """The days between each session and the next."""

    return [(later - earlier).days for earlier, later in pairwise(dates)]


def _step(intent: str, step: int) -> IntentStep:
    """A step of the intent's first started instance."""

    return IntentStep(intent, step, instance=1)


def _sparse() -> Log:
    """A telescope written in sessions 1, 3 and 5 alone, with no ETA."""

    writer = Writer()
    scope = writer.install(1)
    writer.refocus(scope, 3, HIGH)
    writer.read(scope, 5)

    return writer.log


def _install_and_attach(attached_in: int) -> Log:
    """A telescope installed in session 1, then a camera due within 7 days."""

    writer = Writer()
    scope = writer.install(1, step=_step(INSTALL_AND_ATTACH.name, 0))
    writer.attach(scope, attached_in, step=_step(INSTALL_AND_ATTACH.name, 1))

    return writer.log


def test_every_session_is_dated_from_the_first_date_range_on() -> None:
    for seed in TASK_SEEDS:
        dates = _dates(_built(_sparse(), task_seed=seed))

        # Sessions 2 and 4 hold no record, and are dated all the same.
        assert len(dates) == 5
        assert FIRST_DATES.earliest <= dates[0] <= FIRST_DATES.latest


def test_with_room_every_gap_is_in_the_idle_range() -> None:
    idle = PACK.idle_range
    assert idle is not None

    for seed in TASK_SEEDS:
        gaps = _gaps(_dates(_built(_sparse(), task_seed=seed)))

        assert all(idle.lo <= gap <= idle.hi for gap in gaps), gaps


def test_the_first_date_and_the_gaps_are_drawn_not_fixed() -> None:
    dated = [_dates(_built(_sparse(), task_seed=seed)) for seed in TASK_SEEDS]

    assert len({dates[0] for dates in dated}) > 1
    assert len({tuple(_gaps(dates)) for dates in dated}) > 1


def test_a_gap_squeezed_below_the_idle_range_is_its_latest_allowed() -> None:
    pack = load(with_idle_range((10, 14)))

    for seed in TASK_SEEDS:
        dates = _dates(_built(_install_and_attach(2), pack, seed))

        # The camera is due within 7 days, short of the 10 preferred.
        assert _gaps(dates) == [7]


def test_a_gap_held_above_the_idle_range_is_its_earliest_allowed() -> None:
    pack = load(with_idle_range((1, 1)))
    writer = Writer()
    scope = writer.install(1, step=_step(INSTALL_AND_REFOCUS.name, 0))
    writer.refocus(scope, 2, HIGH, step=_step(INSTALL_AND_REFOCUS.name, 1))

    for seed in TASK_SEEDS:
        dates = _dates(_built(writer.log, pack, seed))

        # The refocus comes 2 days on at the least, and nothing caps it.
        assert _gaps(dates) == [2]


def test_a_window_over_several_gaps_keeps_every_later_session_datable() -> None:
    writer = Writer()
    scope = writer.install(1)
    writer.repair(scope, 2, step=_step(REPAIR_AND_RETURN.name, 0))
    writer.read(scope, 3)
    writer.read(scope, 4)
    writer.bring_back(scope, 5, step=_step(REPAIR_AND_RETURN.name, 1))

    for seed in TASK_SEEDS:
        days = _days(_dates(_built(writer.log, task_seed=seed)))

        # Back within 10 days of the repair, though the idle range alone
        # could put three gaps of up to 6 between.
        assert days[4] - days[1] <= 10


def test_constraints_that_cannot_be_met_raise() -> None:
    # Eight gaps of a day at the least, and the camera due within 7.
    base = _install_and_attach(attached_in=9)

    with pytest.raises(UndatableLog):
        construct_challenge(base, PACK, CONFIG, ONE_VERSION, 0)


def test_the_report_holds_the_span_from_first_to_last_date() -> None:
    challenge = _built(_sparse(), load(with_idle_range((3, 3))))

    # Four gaps of 3 days, the first session's day not counted.
    assert challenge.report.span == 12


def test_a_pack_with_no_idle_range_cannot_date_a_log() -> None:
    with pytest.raises(ValueError, match="no idle range"):
        construct_challenge(_sparse(), load(BASE_PACK), CONFIG, ONE_VERSION, 0)


def test_the_base_log_keeps_its_undated_rows() -> None:
    base = _sparse()

    _built(base)

    assert all(row.date is None for row in base.sessions.values())


def test_a_first_date_range_of_one_day_fixes_the_first_date() -> None:
    day = datetime.date(2025, 6, 1)
    config = replace(
        CONFIG,
        challenge=replace(CONFIG.challenge, first_date=DateRange(day, day)),
    )

    for seed in TASK_SEEDS:
        assert (
            _dates(_built(_sparse(), task_seed=seed, config=config))[0] == day
        )


def _check_dates(challenge: Challenge, pack: LoadedPack) -> None:
    """Assert the dates start in the first range and meet every bound."""

    dates = _dates(challenge)
    days = _days(dates)
    constraints = log_constraints(challenge.merged_log, pack)

    # The idle-range preference is left to the hand-written logs above,
    # whose right gaps are known without working them out again here.
    assert FIRST_DATES.earliest <= dates[0] <= FIRST_DATES.latest
    assert all(earlier < later for earlier, later in pairwise(days))
    assert all(meets(days, constraint) for constraint in constraints)


# The synthetic behaviour's arcs, each step bound by an ETA, over 8 sessions.
SYNTHETIC_KEYS = st.builds(ScenarioKey, seed=SEEDS, num_sessions=st.just(8))


@given(key=SYNTHETIC_KEYS, task_seed=SEEDS)
@settings(max_examples=30, deadline=None)
def test_generated_backbones_are_dated_within_every_bound(
    key: ScenarioKey, task_seed: int
) -> None:
    base, _, _ = generate(key, PACK, UNIFORM_TIERS, Uniform())

    outcome = construct_challenge(base, PACK, CONFIG, ONE_VERSION, task_seed)
    assume(isinstance(outcome, Challenge))
    assert isinstance(outcome, Challenge)

    _check_dates(outcome, PACK)


@pytest.fixture(scope="module")
def finance() -> LoadedPack:
    """The finance pack, loaded once."""

    return load(FINANCE_PACK)


# The test config's one level, which its tiers split.
FINANCE_KEYS = [ScenarioKey(seed, num_sessions=8) for seed in (0, 1, 2)]


@pytest.mark.parametrize("key", FINANCE_KEYS, ids=str)
def test_finance_backbones_are_dated_within_every_bound(
    finance: LoadedPack, key: ScenarioKey
) -> None:
    base, _, _ = generate(key, finance, CONFIG.tiers, Uniform())

    outcome = construct_challenge(base, finance, CONFIG, ONE_VERSION, 0)
    assert isinstance(outcome, Challenge), outcome

    _check_dates(outcome, finance)
