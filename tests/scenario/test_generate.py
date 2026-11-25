from collections import Counter
from random import Random

import pytest
from hypothesis import given
from hypothesis import strategies as st

from mbench.config import Band, BenchmarkConfig, Grid, Tiers
from mbench.core.records.log import Log
from mbench.packs.loader import load
from mbench.scenario.choosers import Candidate, ChooserLog, SessionContext
from mbench.scenario.generate import generate
from mbench.scenario.key import ScenarioKey
from mbench.scenario.report import GenerationReport, SessionReport
from tests.packs.base.behaviour import SYNTHETIC_PACK

PACK = load(SYNTHETIC_PACK)

# Levels need not be the config's: the key alone says how many sessions.
CONFIG = BenchmarkConfig(
    pack="synthetic",
    tiers=Tiers(edges=(2, 5, 9, 14), mix=(1, 2, 1)),
    grid=Grid(num_sessions=(4,)),
)

# Written out rather than read from the config, so a wrong band shows.
BANDS = {0: Band(2, 5), 1: Band(5, 9), 2: Band(9, 14)}

seeds = st.integers(min_value=0, max_value=2**64 - 1)


class NeverAsked:
    """A chooser that fails the test if the loop ever asks it."""

    def choose(
        self, ctx: SessionContext, legal: list[Candidate], rng: Random
    ) -> Candidate | None:
        """Fail, since no intent is started yet."""

        raise AssertionError("the chooser was asked")


def _generate(key: ScenarioKey) -> tuple[Log, ChooserLog, GenerationReport]:
    return generate(key, PACK, CONFIG, NeverAsked())


def _tiers(key: ScenarioKey) -> tuple[int | None, ...]:
    sessions = _generate(key)[0].sessions
    return tuple(sessions[index].tier for index in sorted(sessions))


@given(seed=seeds)
def test_eight_sessions_split_two_four_two_for_every_seed(seed: int) -> None:
    tiers = _tiers(ScenarioKey(seed, num_sessions=8))

    assert Counter(tiers) == {0: 2, 1: 4, 2: 2}


@pytest.mark.parametrize("quarters", [1, 3, 12])
@given(seed=seeds)
def test_every_level_gets_the_exact_mix(quarters: int, seed: int) -> None:
    tiers = _tiers(ScenarioKey(seed, num_sessions=4 * quarters))

    assert Counter(tiers) == {0: quarters, 1: 2 * quarters, 2: quarters}


def test_some_two_seeds_order_the_tiers_differently() -> None:
    orders = {_tiers(ScenarioKey(seed, num_sessions=8)) for seed in range(10)}

    assert len(orders) > 1


@given(seed=seeds)
def test_one_key_gives_the_same_calendar_twice(seed: int) -> None:
    key = ScenarioKey(seed, num_sessions=8)

    assert _generate(key) == _generate(key)


# A pinned calendar catches drift across runs and Python versions, which
# two calls in one process cannot; it changes only if the streams do.
def test_a_key_gives_its_recorded_calendar() -> None:
    tiers = _tiers(ScenarioKey(7, num_sessions=8))

    assert tiers == (2, 0, 1, 2, 0, 1, 1, 1)


def test_the_base_log_is_a_session_table_of_index_and_tier_alone() -> None:
    base_log, _, _ = _generate(ScenarioKey(7, num_sessions=8))

    assert base_log.accepted == ()
    assert sorted(base_log.sessions) == list(range(1, 9))
    for index, row in base_log.sessions.items():
        assert row.index == index
        assert row.tier in BANDS
        assert row.date is None


@pytest.mark.parametrize("num_sessions", [6, 2, 0, -4])
def test_a_session_count_the_mix_cannot_split_is_refused(
    num_sessions: int,
) -> None:
    with pytest.raises(ValueError, match="num_sessions"):
        _generate(ScenarioKey(1, num_sessions))


def test_the_report_holds_the_key_and_each_sessions_tier_and_band() -> None:
    key = ScenarioKey(7, num_sessions=8)

    base_log, _, report = _generate(key)

    assert report == GenerationReport(
        key=key,
        sessions=tuple(
            SessionReport(index, tier=row.tier, band=BANDS[row.tier])
            for index, row in sorted(base_log.sessions.items())
            if row.tier is not None
        ),
    )
    assert len(report.sessions) == 8


def test_the_loop_starts_nothing_so_the_chooser_logs_nothing() -> None:
    _, chooser_log, _ = _generate(ScenarioKey(7, num_sessions=4))

    assert chooser_log == ChooserLog()
