from collections import Counter
from random import Random
from typing import cast

import pytest
from hypothesis import given

from mbench.config import BenchmarkConfig, Grid, Tiers
from mbench.core.legality.predicate import Refusal
from mbench.core.legality.replay import replay
from mbench.core.records.commands import InitCommand
from mbench.core.records.log import Disclosure, IntentStep, Log
from mbench.packs.declared import EventStep, Intent
from mbench.packs.loader import load
from mbench.packs.spec import LoadedPack, Window
from mbench.scenario.choosers import (
    Candidate,
    CandidateKind,
    SessionContext,
    Uniform,
)
from mbench.scenario.generate import generate
from mbench.scenario.key import ScenarioKey
from mbench.scenario.report import ArcOutcome, SchedulingReason
from tests.packs.base.behaviour import (
    ASK_ABOUT,
    CAMERA_ROLE,
    INSTALL,
    RETIRE_LIVE,
    SCOPE,
    SYNTHETIC_PACK,
    ungated_cameras,
    with_intents,
)
from tests.packs.base.pack import (
    ASTRONOMER,
    ATTACH_CAMERA,
    INSTALL_TELESCOPE,
    MOUNTED_ON,
)
from tests.scenario.scripted import (
    SEEDS,
    UNIFORM_CONFIG,
    UNIFORM_KEYS,
    Generated,
    generate_in_band,
    uncapped,
    unmatched_commands,
)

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
# The scripted tests run uncapped, so a low drawn cap can't cut a script
# short; the properties under Uniform below keep the pack's caps.
UNCAPPED_SYNTHETIC = uncapped(SYNTHETIC_PACK)
UNCAPPED_WITH_CAMERA = uncapped(with_intents(INSTALL_WITH_CAMERA))

CAMERA = INSTALL_WITH_CAMERA.name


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
    base_log = generate_in_band(
        [CAMERA, INSTALL.name], UNCAPPED_WITH_CAMERA, (12, 20)
    ).base_log

    assert [
        (command.session, command.action_type) for command in _inits(base_log)
    ] == [(1, INSTALL_TELESCOPE), (1, ATTACH_CAMERA), (1, INSTALL_TELESCOPE)]
    assert [accepted.intent_step for accepted in base_log.accepted] == [
        IntentStep(CAMERA, step=0, instance=1),
        IntentStep(CAMERA, step=1, instance=1),
        IntentStep(INSTALL.name, step=0, instance=2),
    ]


def test_intent_instances_keep_counting_across_sessions() -> None:
    base_log = generate_in_band(
        [INSTALL.name] * 3, UNCAPPED_SYNTHETIC, (6, 7), num_sessions=3
    ).base_log

    assert [
        (accepted.command.session, accepted.intent_step)
        for accepted in base_log.accepted
    ] == [
        (session, IntentStep(INSTALL.name, step=0, instance=session))
        for session in (1, 2, 3)
    ]


def test_a_roleless_intent_is_offered_once_per_session() -> None:
    generated = generate_in_band(
        [INSTALL.name], UNCAPPED_SYNTHETIC, (12, 20), num_sessions=2
    )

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
    generated = generate_in_band(
        [INSTALL.name], UNCAPPED_WITH_CAMERA, (7, high)
    )

    first, after = _offering(generated, CAMERA)
    assert first == (1, True)
    assert after == (1, offered_after)


def test_a_session_whose_legal_list_runs_empty_ends_with_a_shortfall() -> None:
    # The telescope says 6 of the 7 asked and can't start twice, and its
    # one errand left in, a camera saying 3, reaches 9.
    generated = generate_in_band([INSTALL.name], UNCAPPED_SYNTHETIC, (7, 9))

    # The chooser is not asked again once the list is empty.
    (session,) = generated.report.sessions
    assert len(generated.offers) == 1
    assert (session.length, session.shortfall) == (6, 1)


def test_the_chooser_log_has_a_row_per_pick_with_the_number_offered() -> None:
    generated = generate_in_band(
        [CAMERA, INSTALL.name], UNCAPPED_WITH_CAMERA, (12, 20)
    )
    picks = generated.chooser_log.picks

    assert [(pick.session, pick.offered) for pick in picks] == [
        (offer.session, len(offer.legal)) for offer in generated.offers[:2]
    ]
    assert [pick.chosen for pick in picks] == [
        Candidate(CAMERA, CandidateKind.START, (), 9),
        Candidate(INSTALL.name, CandidateKind.START, (), 6),
    ]


def test_a_refused_dry_run_is_counted_under_its_intent_and_reason() -> None:
    # Three telescopes take every mount code, so the fourth is refused and
    # the fourth session never offers the install.
    generated = generate_in_band(
        [INSTALL.name] * 3, UNCAPPED_SYNTHETIC, (6, 7), num_sessions=4
    )

    assert _offering(generated, INSTALL.name)[3] == (4, False)
    # The arcs that start with an install are refused alike.
    assert {
        (intent, reason): count
        for (intent, reason), count in generated.report.refusals.items()
        if intent == INSTALL.name
    } == {(INSTALL.name, Refusal.ANCHOR_SAME_ZONE): 1}


@given(seed=SEEDS)
def test_an_unchosen_candidate_changes_nothing(seed: int) -> None:
    def install_twice(pack: LoadedPack) -> Log:
        """The base log of two sessions that each install a telescope."""

        return generate_in_band(
            [INSTALL.name] * 2, pack, (6, 7), num_sessions=2, seed=seed
        ).base_log

    # The camera errand is dry-run beside every install and never picked.
    assert install_twice(UNCAPPED_WITH_CAMERA) == install_twice(
        UNCAPPED_SYNTHETIC
    )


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
        generate(
            ScenarioKey(1, num_sessions=1),
            UNCAPPED_SYNTHETIC,
            config,
            Stranger(),
        )


# The packs the properties under Uniform run on. All keep the synthetic
# arcs, so the properties hold with arcs too.
# READs of any live entity, while telescopes are retired around them.
WITH_READS = load(with_intents(ASK_ABOUT, RETIRE_LIVE))
WITH_CAMERA = load(with_intents(INSTALL_WITH_CAMERA))
# INITs whose telescope only a role filter guards, as a finance card's
# account, while telescopes are retired around them.
WITH_FILTERS = load(ungated_cameras(with_intents(RETIRE_LIVE)))


@pytest.mark.parametrize("pack", [WITH_CAMERA, WITH_READS, WITH_FILTERS])
@given(key=UNIFORM_KEYS)
def test_a_uniform_base_log_replays_with_no_illegal_position(
    pack: LoadedPack, key: ScenarioKey
) -> None:
    base_log, _, _ = generate(key, pack, UNIFORM_CONFIG, Uniform())

    assert replay(base_log, pack) is None


@pytest.mark.parametrize("pack", [WITH_CAMERA, WITH_READS, WITH_FILTERS])
@given(key=UNIFORM_KEYS)
def test_every_command_carries_the_intent_step_that_made_it(
    pack: LoadedPack, key: ScenarioKey
) -> None:
    base_log, _, _ = generate(key, pack, UNIFORM_CONFIG, Uniform())

    # Nothing but intents writes a backbone, so every command has one.
    assert unmatched_commands(base_log, pack) == []


@given(key=UNIFORM_KEYS)
def test_equal_keys_give_equal_outputs(key: ScenarioKey) -> None:
    first = generate(key, WITH_CAMERA, UNIFORM_CONFIG, Uniform())
    second = generate(key, WITH_CAMERA, UNIFORM_CONFIG, Uniform())

    assert first == second


@given(key=UNIFORM_KEYS)
def test_every_session_ends_in_its_band_unless_forced_over_or_short(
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
        # The overshoot is all a session says past the most its band holds.
        assert session.length - session.forced_overshoot < session.band.high
        if not (session.forced_overshoot or session.shortfall):
            assert session.band.low <= session.length < session.band.high


@pytest.mark.parametrize("pack", [WITH_CAMERA, WITH_READS, WITH_FILTERS])
@given(key=UNIFORM_KEYS)
def test_forced_steps_open_their_session(
    pack: LoadedPack, key: ScenarioKey
) -> None:
    base_log, _, report = generate(key, pack, UNIFORM_CONFIG, Uniform())

    forced = {
        (arc_step.instance, arc_step.step)
        for arc_step in report.arc_steps
        if arc_step.outcome is ArcOutcome.FORCED
    }
    for index in base_log.sessions:
        steps = [
            (accepted.intent_step.instance, accepted.intent_step.step)
            for accepted in base_log.accepted
            if accepted.command.session == index
            and accepted.intent_step is not None
        ]
        # Per arc forced here, its forced step; the rest of its step group
        # runs with it, and the arc runs nothing else in the session.
        forced_here = dict(pair for pair in steps if pair in forced)
        opening = {
            (instance, step)
            for instance, step in steps
            if instance in forced_here and step >= forced_here[instance]
        }
        assert set(steps[: len(opening)]) == opening


@pytest.mark.parametrize("pack", [WITH_CAMERA, WITH_READS, WITH_FILTERS])
def test_uniform_runs_arcs_for_some_seeds(pack: LoadedPack) -> None:
    # Else the properties would hold with no arc ever run.
    due_picks = [
        pick
        for seed in range(10)
        for pick in generate(
            ScenarioKey(seed, num_sessions=4), pack, UNIFORM_CONFIG, Uniform()
        )[1].picks
        if pick.chosen.kind is CandidateKind.DUE
    ]
    # Uniform mostly picks a due step before its window ends, so a forced
    # one is rarer and wants more seeds.
    forced = [
        arc_step
        for seed in range(100)
        for arc_step in generate(
            ScenarioKey(seed, num_sessions=4), pack, UNIFORM_CONFIG, Uniform()
        )[2].arc_steps
        if arc_step.outcome is ArcOutcome.FORCED
    ]

    assert due_picks
    assert forced


def _in_window(gap: int | None, window: Window) -> bool:
    """Whether the gap falls inside the window."""

    return gap is not None and window.min_sessions <= gap <= window.max_sessions


@pytest.mark.parametrize("pack", [WITH_CAMERA, WITH_READS, WITH_FILTERS])
@given(key=UNIFORM_KEYS)
def test_arc_steps_settle_in_their_windows_and_a_drop_ends_the_arc(
    pack: LoadedPack, key: ScenarioKey
) -> None:
    base_log, _, report = generate(key, pack, UNIFORM_CONFIG, Uniform())

    ran = {
        (accepted.intent_step.instance, accepted.intent_step.step)
        for accepted in base_log.accepted
        if accepted.intent_step is not None
    }
    settled = [(step.instance, step.step) for step in report.arc_steps]
    assert len(settled) == len(set(settled))

    for arc_step in report.arc_steps:
        window = pack.intents[arc_step.intent].steps[arc_step.step].window
        assert isinstance(window, Window)
        if arc_step.outcome is not ArcOutcome.DROPPED:
            assert (arc_step.instance, arc_step.step) in ran
            assert _in_window(arc_step.gap, window)
            if arc_step.outcome is ArcOutcome.FORCED:
                assert arc_step.gap == window.max_sessions
            continue

        # A dropped step ends its arc: no later step is settled or run.
        assert not {
            (instance, step)
            for instance, step in ran | set(settled)
            if instance == arc_step.instance and step > arc_step.step
        }
        if arc_step.reason == SchedulingReason.SCENARIO_ENDED:
            assert arc_step.gap is None
        elif arc_step.reason == SchedulingReason.WINDOW_MISSED:
            assert arc_step.gap == window.max_sessions
        else:
            assert _in_window(arc_step.gap, window)
