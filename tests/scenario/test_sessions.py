from collections import Counter
from collections.abc import Iterable
from random import Random
from typing import cast

import pytest
from hypothesis import given
from hypothesis import strategies as st

from mbench.config import BenchmarkConfig, Grid, Tiers
from mbench.core.legality.predicate import Refusal
from mbench.core.legality.replay import replay
from mbench.core.records.commands import InitCommand
from mbench.core.records.log import Disclosure, IntentStep, Log
from mbench.packs.declared import EventStep, Intent
from mbench.packs.loader import load
from mbench.packs.spec import LoadedPack
from mbench.scenario.choosers import (
    Candidate,
    CandidateKind,
    SessionContext,
    Uniform,
)
from mbench.scenario.generate import generate
from mbench.scenario.key import ScenarioKey
from tests.packs.base.behaviour import (
    CAMERA_ROLE,
    INSTALL,
    SCOPE,
    SYNTHETIC_PACK,
    with_intents,
)
from tests.packs.base.pack import (
    ASTRONOMER,
    ATTACH_CAMERA,
    INSTALL_TELESCOPE,
    MOUNTED_ON,
)
from tests.scenario.scripted import Generated, Wish, generate_scripted

# A one-session errand with no roles: a new telescope with a camera on it.
INSTALL_WITH_CAMERA = Intent(
    "install_with_camera",
    roles={},
    steps=(
        EventStep(INSTALL_TELESCOPE, creates=SCOPE, initiator=ASTRONOMER.name),
        EventStep(
            ATTACH_CAMERA,
            creates=CAMERA_ROLE,
            links={MOUNTED_ON: SCOPE},
            initiator=ASTRONOMER.name,
        ),
    ),
)

# Of the synthetic intents, only installing a telescope has no roles and
# one step group. It says 6 disclosures, and with a camera 9. Only three
# mount codes exist, so a fourth telescope can't be named apart. The
# intents with roles bind the telescopes once they exist.
SYNTHETIC = load(SYNTHETIC_PACK)
WITH_CAMERA = load(with_intents(INSTALL_WITH_CAMERA))

CAMERA = INSTALL_WITH_CAMERA.name

seeds = st.integers(min_value=0, max_value=2**64 - 1)


def _generate(
    script: Iterable[Wish],
    pack: LoadedPack,
    band: tuple[int, int],
    num_sessions: int = 1,
    seed: int = 1,
) -> Generated:
    """Generate with every session in the band, picking as scripted."""

    low, high = band
    config = BenchmarkConfig(
        pack="synthetic",
        tiers=Tiers(edges=(low, high), mix=(1,)),
        grid=Grid(num_sessions=(1,)),
    )

    return generate_scripted(
        script, pack, config, ScenarioKey(seed, num_sessions)
    )


def _offering(generated: Generated, intent: str) -> list[tuple[int, bool]]:
    """Per chooser call, the session and whether it offered the intent."""

    return [
        (offer.session, any(c.intent == intent for c in offer.legal))
        for offer in generated.offers
    ]


def _inits(base_log: Log) -> list[InitCommand]:
    """The log's commands, every one of them an INIT here."""

    commands = [accepted.command for accepted in base_log.accepted]
    assert all(isinstance(command, InitCommand) for command in commands)

    return cast(list[InitCommand], commands)


def test_a_session_holds_the_picked_intents_commands_in_pick_order() -> None:
    base_log = _generate([CAMERA, INSTALL.name], WITH_CAMERA, (12, 20)).base_log

    assert [
        (command.session, command.action_type) for command in _inits(base_log)
    ] == [(1, INSTALL_TELESCOPE), (1, ATTACH_CAMERA), (1, INSTALL_TELESCOPE)]
    assert [accepted.intent_step for accepted in base_log.accepted] == [
        IntentStep(CAMERA, step=0, instance=1),
        IntentStep(CAMERA, step=1, instance=1),
        IntentStep(INSTALL.name, step=0, instance=2),
    ]


def test_intent_instances_keep_counting_across_sessions() -> None:
    base_log = _generate(
        [INSTALL.name] * 3, SYNTHETIC, (6, 7), num_sessions=3
    ).base_log

    assert [
        (accepted.command.session, accepted.intent_step)
        for accepted in base_log.accepted
    ] == [
        (session, IntentStep(INSTALL.name, step=0, instance=session))
        for session in (1, 2, 3)
    ]


def test_a_roleless_intent_is_offered_once_per_session() -> None:
    generated = _generate([INSTALL.name], SYNTHETIC, (12, 20), num_sessions=2)

    # After its pick the session offers the new telescope's errands, not a
    # second install; the next session offers the install anew.
    assert _offering(generated, INSTALL.name) == [
        (1, True),
        (1, False),
        (2, True),
    ]


@pytest.mark.parametrize(
    ("high", "offered_after"),
    [
        # Once the telescope's 6 are said, the camera errand's 9 reach 15,
        # the band's upper edge, so it is not offered again.
        (15, False),
        (16, True),
    ],
)
def test_a_candidate_reaching_the_bands_upper_edge_is_not_offered(
    high: int, offered_after: bool
) -> None:
    generated = _generate([INSTALL.name], WITH_CAMERA, (7, high))

    first, after = _offering(generated, CAMERA)
    assert first == (1, True)
    assert after == (1, offered_after)


def test_a_session_whose_legal_list_runs_empty_ends_with_a_shortfall() -> None:
    # The telescope says 6 of the 7 asked and can't start twice, and its
    # one errand left in, a camera saying 3, reaches 9.
    generated = _generate([INSTALL.name], SYNTHETIC, (7, 9))

    # The chooser is not asked again once the list is empty.
    (session,) = generated.report.sessions
    assert len(generated.offers) == 1
    assert (session.length, session.shortfall) == (6, 1)


def test_the_chooser_log_has_a_row_per_pick_with_the_number_offered() -> None:
    # The new telescope's errands are all left out of the second offer: it
    # has its camera, isn't in repair, and its condition was written this
    # session, so a repair is refused.
    chooser_log = _generate(
        [CAMERA, INSTALL.name], WITH_CAMERA, (12, 20)
    ).chooser_log

    assert [
        (pick.session, pick.offered, pick.chosen) for pick in chooser_log.picks
    ] == [
        (1, 2, Candidate(CAMERA, CandidateKind.START, (), 9)),
        (1, 1, Candidate(INSTALL.name, CandidateKind.START, (), 6)),
    ]


def test_a_refused_dry_run_is_counted_under_its_intent_and_reason() -> None:
    # Three telescopes take every mount code, so the fourth is refused and
    # the fourth session never offers the install.
    generated = _generate([INSTALL.name] * 3, SYNTHETIC, (6, 7), num_sessions=4)

    assert _offering(generated, INSTALL.name)[3] == (4, False)
    assert generated.report.refusals == {
        (INSTALL.name, Refusal.ANCHOR_SAME_ZONE): 1
    }


@given(seed=seeds)
def test_an_unchosen_candidate_changes_nothing(seed: int) -> None:
    def install_twice(pack: LoadedPack) -> Log:
        """The base log of two sessions that each install a telescope."""

        return _generate(
            [INSTALL.name] * 2, pack, (6, 7), num_sessions=2, seed=seed
        ).base_log

    # The camera errand is dry-run beside every install and never picked.
    assert install_twice(WITH_CAMERA) == install_twice(SYNTHETIC)


class Stranger:
    """A chooser that picks a candidate the loop never offered."""

    def choose(
        self, ctx: SessionContext, legal: list[Candidate], rng: Random
    ) -> Candidate | None:
        """An intent the pack has no such candidate for."""

        return Candidate("made_up", CandidateKind.START, (), 1)


def test_a_pick_off_the_legal_list_is_a_choosers_bug() -> None:
    config = BenchmarkConfig(
        pack="synthetic",
        tiers=Tiers(edges=(6, 7), mix=(1,)),
        grid=Grid(num_sessions=(1,)),
    )

    with pytest.raises(ValueError, match="not on the legal list"):
        generate(ScenarioKey(1, num_sessions=1), SYNTHETIC, config, Stranger())


# Bands this pack can fill. The mount codes run out after three telescopes,
# and the errands bound to them keep the later sessions going.
UNIFORM_CONFIG = BenchmarkConfig(
    pack="synthetic",
    tiers=Tiers(edges=(4, 8, 12, 16), mix=(1, 2, 1)),
    grid=Grid(num_sessions=(4,)),
)
UNIFORM_KEYS = st.builds(ScenarioKey, seed=seeds, num_sessions=st.just(4))


@given(key=UNIFORM_KEYS)
def test_a_uniform_base_log_replays_with_no_illegal_position(
    key: ScenarioKey,
) -> None:
    base_log, _, _ = generate(key, WITH_CAMERA, UNIFORM_CONFIG, Uniform())

    assert replay(base_log, WITH_CAMERA) is None


@given(key=UNIFORM_KEYS)
def test_equal_keys_give_equal_outputs(key: ScenarioKey) -> None:
    first = generate(key, WITH_CAMERA, UNIFORM_CONFIG, Uniform())
    second = generate(key, WITH_CAMERA, UNIFORM_CONFIG, Uniform())

    assert first == second


@given(key=UNIFORM_KEYS)
def test_every_session_says_less_than_its_bands_upper_edge(
    key: ScenarioKey,
) -> None:
    base_log, _, report = generate(key, WITH_CAMERA, UNIFORM_CONFIG, Uniform())

    said = Counter(
        record.session
        for record in base_log.records
        if isinstance(record, Disclosure)
    )
    for session in report.sessions:
        assert session.length == said[session.index]
        assert session.length < session.band.high
