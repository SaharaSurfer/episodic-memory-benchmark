from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mbench.config import BenchmarkConfig, Tiers, load_config
from mbench.core.dates import feasible, log_constraints
from mbench.core.legality.replay import replay
from mbench.core.records.log import Log
from mbench.packs.spec import LoadedPack
from mbench.scenario.choosers import CandidateKind, ChooserLog, Uniform
from mbench.scenario.generate import generate
from mbench.scenario.key import ScenarioKey
from mbench.scenario.report import GenerationReport
from tests.scenario.scripted import SEEDS, live_counts, unmatched_commands

COMMITTED = Path(__file__).resolve().parents[3] / "benchmark.toml"

# The seeds are constants, so an intent that some change to the pack's
# placeholder numbers can no longer start fails here. Each level of the
# committed config has some, and between them every intent starts. A change to
# how values or picks are drawn shifts every backbone at once, and may mean
# picking the seeds again.
BATCH = {16: (0, 7), 40: (0, 7), 64: (0,)}

# The cheapest level, for the properties: each example is a generation.
PROPERTY_KEYS = st.builds(
    ScenarioKey,
    seed=SEEDS,
    num_sessions=st.just(load_config(COMMITTED).grid.num_sessions[0]),
)
FEW_EXAMPLES = settings(max_examples=4, deadline=None)

type Outputs = tuple[Log, ChooserLog, GenerationReport]


@pytest.fixture(scope="module")
def config() -> BenchmarkConfig:
    """The committed config, so its levels and tiers are what run."""

    return load_config(COMMITTED)


@pytest.fixture(scope="module")
def tiers(config: BenchmarkConfig) -> Tiers:
    """The committed config's tiers, all generation reads of it."""

    return config.tiers


@pytest.fixture(scope="module")
def batch(loaded: LoadedPack, tiers: Tiers) -> dict[ScenarioKey, Outputs]:
    """The batch generated once under Uniform, per key."""

    return {
        key: generate(key, loaded, tiers, Uniform())
        for level, seeds in BATCH.items()
        for key in (ScenarioKey(seed, level) for seed in seeds)
    }


def test_the_batch_covers_every_level_of_the_config(
    config: BenchmarkConfig,
) -> None:
    assert set(BATCH) == set(config.grid.num_sessions)


def test_every_base_log_replays_clean_with_feasible_dates(
    loaded: LoadedPack, batch: dict[ScenarioKey, Outputs]
) -> None:
    for key, (base_log, _, _) in batch.items():
        assert replay(base_log, loaded) is None, key
        assert feasible(key.num_sessions, log_constraints(base_log, loaded)), (
            key
        )


def test_every_intent_starts_somewhere_in_the_batch(
    loaded: LoadedPack, batch: dict[ScenarioKey, Outputs]
) -> None:
    started = {
        pick.chosen.intent
        for _, chooser_log, _ in batch.values()
        for pick in chooser_log.picks
        if pick.chosen.kind is CandidateKind.START
    }

    assert set(loaded.intents) - started == set()


def test_every_session_of_the_batch_reaches_its_band(
    batch: dict[ScenarioKey, Outputs],
) -> None:
    # The short band's upper edge must exceed the largest opening step
    # group, or a short session, the first among them, can start nothing.
    short = [
        (key, session.index)
        for key, (_, _, report) in batch.items()
        for session in report.sessions
        if session.shortfall
    ]

    assert short == []


@FEW_EXAMPLES
@given(key=PROPERTY_KEYS)
def test_equal_keys_give_equal_outputs(
    loaded: LoadedPack, tiers: Tiers, key: ScenarioKey
) -> None:
    first = generate(key, loaded, tiers, Uniform())
    second = generate(key, loaded, tiers, Uniform())

    assert first == second


@FEW_EXAMPLES
@given(key=PROPERTY_KEYS)
def test_no_capped_type_ever_holds_more_live_entities_than_its_cap(
    loaded: LoadedPack, tiers: Tiers, key: ScenarioKey
) -> None:
    base_log, _, report = generate(key, loaded, tiers, Uniform())

    assert report.live_caps
    for counts in live_counts(base_log, loaded):
        for entity_type, cap in report.live_caps.items():
            assert counts[entity_type] <= cap


@FEW_EXAMPLES
@given(key=PROPERTY_KEYS)
def test_every_command_carries_the_intent_step_that_made_it(
    loaded: LoadedPack, tiers: Tiers, key: ScenarioKey
) -> None:
    base_log, _, _ = generate(key, loaded, tiers, Uniform())

    # Nothing but intents writes a backbone, so every command has one.
    assert unmatched_commands(base_log, loaded) == []
