from hypothesis import given

from mbench.packs.loader import load
from mbench.scenario.choosers import Uniform
from mbench.scenario.generate import generate
from mbench.scenario.key import ScenarioKey
from mbench.scenario.report import StepRefusal
from tests.packs.base.behaviour import (
    RETIRE_LIVE,
    SYNTHETIC_PACK,
    with_intents,
    with_live_cap,
)
from tests.packs.base.pack import (
    TELESCOPE,
)
from tests.scenario.fixtures import INSTALL_TWO
from tests.scenario.scripted import (
    SEEDS,
    UNIFORM_KEYS,
    UNIFORM_SESSIONS,
    UNIFORM_TIERS,
    PickNothing,
    live_counts,
)

PACK = load(SYNTHETIC_PACK)


@given(seed=SEEDS)
def test_a_drawn_cap_is_inside_its_range_and_equal_for_equal_keys(
    seed: int,
) -> None:
    key = ScenarioKey(seed, UNIFORM_SESSIONS)
    bounds = PACK.live_caps[TELESCOPE]

    _, _, report = generate(key, PACK, UNIFORM_TIERS, PickNothing())
    # A chooser drawing as it goes, so caps sharing its stream would differ.
    _, _, again = generate(key, PACK, UNIFORM_TIERS, Uniform())

    # A camera has no range, so it has no cap.
    assert report.live_caps.keys() == {TELESCOPE}
    assert bounds.lo <= report.live_caps[TELESCOPE] <= bounds.hi
    assert again.live_caps == report.live_caps


def test_some_two_seeds_draw_different_caps() -> None:
    caps = {
        generate(
            ScenarioKey(seed, UNIFORM_SESSIONS),
            PACK,
            UNIFORM_TIERS,
            PickNothing(),
        )[2].live_caps[TELESCOPE]
        for seed in range(20)
    }

    assert len(caps) > 1


# Retiring frees room under the cap, so installs keep coming.
TURNOVER = with_intents(RETIRE_LIVE, INSTALL_TWO)
WITH_TURNOVER = load(TURNOVER)
# The same with the telescope's range taken away, so no type has one.
UNRANGED_TURNOVER = load(with_live_cap(TELESCOPE, None, base=TURNOVER))


@given(key=UNIFORM_KEYS)
def test_a_type_with_no_range_is_never_refused(key: ScenarioKey) -> None:
    # With the range, most seeds' installs reach the cap and are refused.
    _, _, report = generate(key, UNRANGED_TURNOVER, UNIFORM_TIERS, Uniform())

    assert report.live_caps == {}
    assert not any(
        reason is StepRefusal.LIVE_CAP for _, reason in report.refusals
    )


@given(key=UNIFORM_KEYS)
def test_no_capped_type_ever_holds_more_live_entities_than_its_cap(
    key: ScenarioKey,
) -> None:
    base_log, _, report = generate(key, WITH_TURNOVER, UNIFORM_TIERS, Uniform())

    assert report.live_caps
    for counts in live_counts(base_log, WITH_TURNOVER):
        for entity_type, cap in report.live_caps.items():
            assert counts[entity_type] <= cap
