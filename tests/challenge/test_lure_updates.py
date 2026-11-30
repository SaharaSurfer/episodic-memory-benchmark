from collections import Counter, defaultdict
from dataclasses import replace

import pytest

from mbench.challenge.construction import (
    Challenge,
    NoCandidateLeft,
    SlotKind,
    construct_challenge,
)
from mbench.challenge.spec import ChallengeSpec
from mbench.config import BenchmarkConfig
from mbench.core.folds.graph import Graph
from mbench.core.records.commands import MutateCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import InitEvent
from mbench.core.regeneration_log import Level, Outcome
from mbench.core.values.protocol import ValueClass
from mbench.packs.spec import LoadedPack
from tests.challenge.building import (
    CONFIG,
    ONE_VERSION,
    SEEDS,
    assert_even_shares,
    built,
)
from tests.challenge.writer import (
    LOOKALIKE_FOCAL_LENGTH_ASKED,
    LOOKALIKE_MAGNIFICATION_ASKED,
    REPAIRED_AFTER_INSTALL,
    focal_length_lure_backbone,
    no_lookalike_backbone,
)
from tests.packs.base.behaviour import INSTALL_AND_REFOCUS
from tests.packs.base.pack import INSTALL_TELESCOPE, MAGNIFICATION, MOUNT_CODE
from tests.packs.base.samplers import FOCAL_LENGTH

# The reasons a lure is rebuilt for, by their names, as the regeneration
# log reads them.
UPDATE_UNPLACED = "update_unplaced"
NO_UPDATE_SLOT = "no_update_slot"

# Tasks per cell the share of lures updated is read over.
TASKS = 40
# Long enough that three top-ups rarely take the last sessions first.
SESSIONS = 12
# Enough draws that an even share, three standard deviations wide, leaves
# out the skew drawing the session first would give.
SHARE_SEEDS = 200


def _config(probability: float, *, rebuilds: int = 1) -> BenchmarkConfig:
    """The test config with these lure-update numbers, in one attempt."""

    # A failed target is never placed anew, so each rebuild counted is one
    # placement's.
    challenge = replace(
        CONFIG.challenge,
        lure_update_probability=probability,
        lure_rebuilds=rebuilds,
        restarts=0,
    )

    return replace(CONFIG, challenge=challenge)


# Every lure updated, in two update slots: a grid of one version and one
# lure at most needs no more.
TWO_UPDATE_SLOTS = replace(
    CONFIG,
    grid=replace(CONFIG.grid, versions=(1,), lures=(0, 1), hops=(0,)),
    challenge=replace(_config(1.0).challenge, update_slots=2),
)


def _lures(challenge: Challenge) -> list[NodeId]:
    """The telescopes the challenge's injections made, in placement order."""

    return [
        record.new_id
        for injection in challenge.injection_log
        for record in injection.accepted.records
        if isinstance(record, InitEvent)
        and record.action_type == INSTALL_TELESCOPE
    ]


def _values(graph: Graph, entity: NodeId, relation: str) -> list[ValueClass]:
    """Every value the pair held in the graph, oldest first."""

    return [node.value for node in graph.update_chain((entity, relation))]


def _rebuilds(
    outcome: Challenge | NoCandidateLeft,
) -> list[tuple[str, Outcome]]:
    """Each rebuild of a lure for its update, its reason and outcome."""

    rebuilt = [
        retry
        for retry in outcome.report.retries
        if retry.reason.value in {UPDATE_UNPLACED, NO_UPDATE_SLOT}
    ]
    # Another lure changes the injections, which the challenge holds.
    assert all(retry.level is Level.BINDING for retry in rebuilt)
    assert all(retry.changes_content for retry in rebuilt)

    return [(retry.reason.value, retry.outcome) for retry in rebuilt]


# A pair holds four focal lengths at most here, so the cells run every
# versions level the grid has at every lures level that injects one.
CELLS = [
    replace(ONE_VERSION, versions=versions, lures=lures)
    for versions in (1, 2, 4)
    for lures in (1, 2)
]


# Per cell, per task seed, the challenge it built.
type Built = dict[ChallengeSpec, dict[int, Challenge]]


def _updated(cells: Built) -> defaultdict[tuple[int, int], set[bool]]:
    """Per task seed and lure ordinal, whether each cell updated the lure."""

    updated: defaultdict[tuple[int, int], set[bool]] = defaultdict(set)

    for by_seed in cells.values():
        for task_seed, challenge in by_seed.items():
            for ordinal, lure in enumerate(_lures(challenge)):
                chain = _values(challenge.g_noisy, lure, FOCAL_LENGTH)
                updated[task_seed, ordinal].add(len(chain) == 2)

    return updated


@pytest.fixture(scope="module")
def focal_length_cells() -> Built:
    """Each cell's challenges on the focal length backbone, by task seed."""

    base, _ = focal_length_lure_backbone(last=SESSIONS)
    cells: Built = {}

    for spec in CELLS:
        cells[spec] = {}
        for task_seed in range(TASKS):
            outcome = construct_challenge(
                base, LOOKALIKE_FOCAL_LENGTH_ASKED, CONFIG, spec, task_seed
            )
            if isinstance(outcome, Challenge):
                cells[spec][task_seed] = outcome

    return cells


def test_about_half_the_injected_lures_carry_a_second_value(
    focal_length_cells: Built,
) -> None:
    # Most tasks build in every cell; at four versions, top-ups placed one
    # by one may take the last sessions first.
    for by_seed in focal_length_cells.values():
        assert len(by_seed) > TASKS * 3 / 4

    # Each cell gives a lure the same answer, which the next test checks,
    # so each lure of a task is one draw of the config's 0.5.
    draws = [
        answer
        for answers in _updated(focal_length_cells).values()
        for answer in answers
    ]
    assert 0.35 < draws.count(True) / len(draws) < 0.65


@pytest.mark.parametrize("spec", CELLS, ids=str)
def test_no_value_of_a_lure_is_one_the_held_pair_holds(
    focal_length_cells: Built, spec: ChallengeSpec
) -> None:
    # The property suite checks this on hand-written backbones too; here it
    # holds at four versions, with two lures, each perhaps updated.
    for challenge in focal_length_cells[spec].values():
        graph = challenge.g_noisy
        (anchor,) = challenge.target_spec.selector.anchor.values.values()
        (held,) = [
            entity.id
            for entity in graph.entity_nodes()
            if _values(graph, entity.id, MOUNT_CODE) == [anchor]
        ]
        for lure in _lures(challenge):
            theirs = _values(graph, lure, FOCAL_LENGTH)
            assert len(theirs) <= 2
            assert set(theirs).isdisjoint(_values(graph, held, FOCAL_LENGTH))
            # `Fresh`: an update moves the lure on to a value of its own.
            assert len(set(theirs)) == len(theirs)


def test_which_lures_are_updated_follows_the_task_seed_not_the_cell(
    focal_length_cells: Built,
) -> None:
    updated = _updated(focal_length_cells)

    # Every versions and lures level gave each lure of a task one answer.
    assert all(len(answers) == 1 for answers in updated.values())


@pytest.mark.parametrize(("probability", "chain"), [(0.0, 1), (1.0, 2)])
def test_a_probability_of_zero_or_one_updates_no_lure_or_every_one(
    probability: float, chain: int
) -> None:
    base, _ = focal_length_lure_backbone()
    two_lures = replace(ONE_VERSION, lures=2)

    for task_seed in range(SEEDS):
        challenge = built(
            base,
            two_lures,
            pack=LOOKALIKE_FOCAL_LENGTH_ASKED,
            task_seed=task_seed,
            config=_config(probability),
        )

        for lure in _lures(challenge):
            assert len(_values(challenge.g_noisy, lure, FOCAL_LENGTH)) == chain


def test_a_lures_update_takes_an_update_slot_and_is_counted() -> None:
    base, _ = focal_length_lure_backbone()
    every_lure = _config(1.0)
    spec = replace(ONE_VERSION, versions=2, lures=2)

    for task_seed in range(SEEDS):
        challenge = built(
            base,
            spec,
            pack=LOOKALIKE_FOCAL_LENGTH_ASKED,
            task_seed=task_seed,
            config=every_lure,
        )

        made = {
            record.new_id: injection.point
            for injection in challenge.injection_log
            for record in injection.accepted.records
            if isinstance(record, InitEvent)
        }
        updates = [
            (command.referent, injection)
            for injection in challenge.injection_log
            if isinstance(command := injection.accepted.command, MutateCommand)
            and command.referent in made
        ]

        # One top-up, then one update per lure in a slot of the kind, in a
        # session after the lure's.
        assert Counter(lure for lure, _ in updates) == Counter(
            _lures(challenge)
        )
        for lure, update in updates:
            assert update.slot.kind is SlotKind.UPDATE
            assert update.point.session > made[lure].session
        assert challenge.report.used_slots[SlotKind.UPDATE] == 3


def test_an_update_in_no_session_after_its_lure_rebuilds_it_once() -> None:
    # Four sessions, so a lure in the last leaves its update none after: the
    # task seed's first build of its lure does.
    base, _ = no_lookalike_backbone(LOOKALIKE_MAGNIFICATION_ASKED)

    challenge = built(
        base,
        replace(ONE_VERSION, lures=1),
        pack=LOOKALIKE_MAGNIFICATION_ASKED,
        task_seed=12,
        config=_config(1.0),
    )

    # The rebuild is the one retry, and only the lure it made is kept.
    assert _rebuilds(challenge) == [(UPDATE_UNPLACED, Outcome.SUCCEEDED)]
    (lure,) = _lures(challenge)
    assert len(_values(challenge.g_noisy, lure, MAGNIFICATION)) == 2


@pytest.mark.parametrize("rebuilds", [1, 0])
def test_an_update_no_lure_can_take_fails_its_target_after_the_rebuilds(
    rebuilds: int,
) -> None:
    # The pair holds two of three magnifications and the lure the third, so
    # no value is left for the lure's update, however it is rebuilt.
    base, _ = no_lookalike_backbone(LOOKALIKE_MAGNIFICATION_ASKED)
    spec = replace(ONE_VERSION, versions=2, lures=1)

    outcome = construct_challenge(
        base,
        LOOKALIKE_MAGNIFICATION_ASKED,
        _config(1.0, rebuilds=rebuilds),
        spec,
        0,
    )

    assert isinstance(outcome, NoCandidateLeft)
    assert _rebuilds(outcome) == [(UPDATE_UNPLACED, Outcome.FAILED)] * (
        1 + rebuilds
    )
    # With no update drawn, the same cell builds.
    built(
        base,
        spec,
        pack=LOOKALIKE_MAGNIFICATION_ASKED,
        config=_config(0.0, rebuilds=rebuilds),
    )


@pytest.mark.parametrize(
    ("task_seed", "rebuilds"),
    [
        (2, [(NO_UPDATE_SLOT, Outcome.SUCCEEDED)]),
        (3, [(NO_UPDATE_SLOT, Outcome.FAILED)] * 2),
    ],
    ids=["rescued", "failed"],
)
def test_an_update_its_lures_tail_left_no_slot_rebuilds_the_lure(
    task_seed: int, rebuilds: list[tuple[str, Outcome]]
) -> None:
    # A lure's repair and return take both update slots unless the arc runs
    # past the last session, which leaves it undone and a slot free. The
    # first task seed's rebuild leaves one free; the second's both don't.
    base, _ = no_lookalike_backbone(REPAIRED_AFTER_INSTALL, last=8)

    outcome = construct_challenge(
        base,
        REPAIRED_AFTER_INSTALL,
        TWO_UPDATE_SLOTS,
        replace(ONE_VERSION, lures=1),
        task_seed,
    )

    assert _rebuilds(outcome) == rebuilds
    if isinstance(outcome, Challenge):
        (lure,) = _lures(outcome)
        assert len(_values(outcome.g_noisy, lure, MAGNIFICATION)) == 2


@pytest.mark.parametrize(
    ("pack", "config", "last"),
    [
        (LOOKALIKE_MAGNIFICATION_ASKED, _config(1.0), 4),
        (REPAIRED_AFTER_INSTALL, TWO_UPDATE_SLOTS, 8),
    ],
    ids=["no-session-after", "no-update-slot"],
)
def test_a_rebuilt_lure_is_kept_once_or_fails_its_target(
    pack: LoadedPack, config: BenchmarkConfig, last: int
) -> None:
    base, _ = no_lookalike_backbone(pack, last=last)
    one_lure = replace(ONE_VERSION, lures=1)

    for task_seed in range(SEEDS):
        outcome = construct_challenge(base, pack, config, one_lure, task_seed)

        rebuilds = _rebuilds(outcome)
        if isinstance(outcome, Challenge):
            # Built at the first try, or at the one rebuild.
            assert [result for _, result in rebuilds] in (
                [],
                [Outcome.SUCCEEDED],
            )
            continue
        # Every try failed: the first and the configured rebuild.
        assert [result for _, result in rebuilds] == [Outcome.FAILED] * 2


def test_a_lure_updates_step_is_drawn_before_its_session() -> None:
    base, _ = no_lookalike_backbone(LOOKALIKE_MAGNIFICATION_ASKED, last=8)

    mirrored: Counter[str] = Counter()
    for task_seed in range(SHARE_SEEDS):
        outcome = construct_challenge(
            base,
            LOOKALIKE_MAGNIFICATION_ASKED,
            _config(1.0),
            replace(ONE_VERSION, lures=1),
            task_seed,
        )
        if not isinstance(outcome, Challenge):
            continue
        (lure,) = _lures(outcome)
        (made,) = (
            record.session
            for record in outcome.merged_log.records
            if isinstance(record, InitEvent) and record.new_id == lure
        )
        (update,) = (
            injection
            for injection in outcome.injection_log
            if isinstance(injection.accepted.command, MutateCommand)
            and injection.accepted.command.referent == lure
        )
        assert update.accepted.intent_step is not None
        mirrored[update.accepted.intent_step.intent] += 1

        # The lure is new, so its update counts from the INIT the lure
        # injected, not from anything in the base.
        assert update.counted_from == made

    # A refocus after an install may land only a session or two after the
    # lure's, the observatory's at any time: drawn session first, the first
    # would take fewer.
    assert_even_shares(
        mirrored, {INSTALL_AND_REFOCUS.name, "observatory_refocus_telescope"}
    )
