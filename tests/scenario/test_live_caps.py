from collections import Counter

from hypothesis import given

from mbench.core.folds.registry import (
    Liveness,
    Registry,
    fold_world,
    liveness,
)
from mbench.core.records.log import Log
from mbench.packs.declared import EventStep, Intent
from mbench.packs.loader import load
from mbench.packs.spec import LoadedPack
from mbench.scenario.choosers import Candidate, Uniform
from mbench.scenario.generate import generate
from mbench.scenario.intents import StepRefusal
from mbench.scenario.key import ScenarioKey
from tests.packs.base.behaviour import (
    INSTALL,
    RETIRE_LIVE,
    SCOPE,
    SYNTHETIC_PACK,
    with_intents,
    with_live_cap,
)
from tests.packs.base.pack import (
    ASTRONOMER,
    INSTALL_TELESCOPE,
    TELESCOPE,
)
from tests.scenario.scripted import (
    SEEDS,
    UNIFORM_CONFIG,
    UNIFORM_KEYS,
    First,
    PickNothing,
    generate_in_band,
)

LIVE_CAP = str(StepRefusal.LIVE_CAP)
OTHER_SCOPE = "other_scope"

# The astronomer sets up two telescopes at once.
INSTALL_TWO = Intent(
    "install_two",
    roles={},
    steps=(
        EventStep(INSTALL_TELESCOPE, creates=SCOPE, initiator=ASTRONOMER.name),
        EventStep(
            INSTALL_TELESCOPE, creates=OTHER_SCOPE, initiator=ASTRONOMER.name
        ),
    ),
)

PACK = load(SYNTHETIC_PACK)


def _capped_at(cap: int, *intents: Intent) -> LoadedPack:
    """The synthetic pack with these intents and telescopes capped at `cap`."""

    return load(
        with_live_cap(TELESCOPE, (cap, cap), base=with_intents(*intents))
    )


def _offered(intent: str, legal: tuple[Candidate, ...]) -> bool:
    """Whether a candidate of the intent is on the list."""

    return any(candidate.intent == intent for candidate in legal)


@given(seed=SEEDS)
def test_a_drawn_cap_is_inside_its_range_and_equal_for_equal_keys(
    seed: int,
) -> None:
    key = ScenarioKey(seed, num_sessions=4)
    bounds = PACK.live_caps[TELESCOPE]

    _, _, report = generate(key, PACK, UNIFORM_CONFIG, PickNothing())
    # A chooser drawing as it goes, so caps sharing its stream would differ.
    _, _, again = generate(key, PACK, UNIFORM_CONFIG, Uniform())

    # A camera has no range, so it has no cap.
    assert report.live_caps.keys() == {TELESCOPE}
    assert bounds.lo <= report.live_caps[TELESCOPE] <= bounds.hi
    assert again.live_caps == report.live_caps


def test_some_two_seeds_draw_different_caps() -> None:
    caps = {
        generate(
            ScenarioKey(seed, num_sessions=4),
            PACK,
            UNIFORM_CONFIG,
            PickNothing(),
        )[2].live_caps[TELESCOPE]
        for seed in range(20)
    }

    assert len(caps) > 1


def test_at_the_cap_an_init_is_not_offered_until_one_turns_terminal() -> None:
    generated = generate_in_band(
        [INSTALL.name, First(RETIRE_LIVE.name), INSTALL.name],
        _capped_at(1, RETIRE_LIVE),
        (6, 7),
        num_sessions=4,
    )

    # One pick fills a session, so the first calls are one per session.
    _, at_cap, after_retiring, *_ = generated.offers

    assert not _offered(INSTALL.name, at_cap.legal)
    assert generated.report.refusals[(INSTALL.name, LIVE_CAP)] >= 1
    # The script picking it here proves it too; this says it outright.
    assert _offered(INSTALL.name, after_retiring.legal)


def test_a_group_with_two_inits_is_refused_at_the_second() -> None:
    generated = generate_in_band(
        [INSTALL.name],
        _capped_at(2, INSTALL_TWO),
        # Wide enough for both installs' disclosures in one session.
        (12, 20),
        num_sessions=2,
    )

    at_start = generated.offers[0]
    # The next session, so the single install may be started again.
    one_below_the_cap = next(
        offer for offer in generated.offers if offer.session == 2
    )

    assert _offered(INSTALL_TWO.name, at_start.legal)
    # The first of its INITs would still fit, so only the second is refused.
    assert _offered(INSTALL.name, one_below_the_cap.legal)
    assert not _offered(INSTALL_TWO.name, one_below_the_cap.legal)
    assert generated.report.refusals[(INSTALL_TWO.name, LIVE_CAP)] >= 1


def _live_counts(base_log: Log, pack: LoadedPack) -> list[Counter[str]]:
    """Per position of the base log, the live entities of each type."""

    counts = []
    registry = Registry()

    for accepted in base_log.accepted:
        registry = fold_world(accepted.records, pack, registry)
        counts.append(
            Counter(
                entry.type
                for entry in registry.entries()
                if liveness(entry, pack) is not Liveness.TERMINAL
            )
        )

    return counts


# Retiring frees room under the cap, so installs keep coming.
TURNOVER = with_intents(RETIRE_LIVE, INSTALL_TWO)
WITH_TURNOVER = load(TURNOVER)
# The same with the telescope's range taken away, so no type has one.
UNRANGED_TURNOVER = load(with_live_cap(TELESCOPE, None, base=TURNOVER))


@given(key=UNIFORM_KEYS)
def test_a_type_with_no_range_is_never_refused(key: ScenarioKey) -> None:
    # With the range, most seeds' installs reach the cap and are refused.
    _, _, report = generate(key, UNRANGED_TURNOVER, UNIFORM_CONFIG, Uniform())

    assert report.live_caps == {}
    assert not any(reason == LIVE_CAP for _, reason in report.refusals)


@given(key=UNIFORM_KEYS)
def test_no_capped_type_ever_holds_more_live_entities_than_its_cap(
    key: ScenarioKey,
) -> None:
    base_log, _, report = generate(
        key, WITH_TURNOVER, UNIFORM_CONFIG, Uniform()
    )

    for counts in _live_counts(base_log, WITH_TURNOVER):
        for entity_type, cap in report.live_caps.items():
            assert counts[entity_type] <= cap
