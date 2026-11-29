from dataclasses import replace
from enum import Enum

import pytest

from mbench.challenge.construction import (
    Challenge,
    Lookalike,
    LookalikeOrigin,
    NearEditFailure,
    NoCandidateLeft,
    SlotKind,
    construct_challenge,
)
from mbench.config import BenchmarkConfig
from mbench.core.folds.graph import Graph
from mbench.core.records.commands import InitCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import InitEvent, Log
from mbench.core.regeneration_log import Level, Outcome, Retry
from mbench.core.values.protocol import ValueClass
from mbench.packs.spec import LoadedInitStep, LoadedPack
from tests.challenge.building import (
    CONFIG,
    ONE_VERSION,
    SEEDS,
    TWO_VERSIONS,
    backbone_lookalike,
    built,
)
from tests.challenge.writer import (
    INSTALLED_AT_A1,
    INSTALLED_AT_LOW,
    INSTALLED_WITH_A_CAMERA,
    LOOKALIKE_MAGNIFICATION_ASKED,
    SCOPED_LOOKALIKE_PACK,
    WIDE_LOOKALIKE_PACK,
    Writer,
    no_lookalike_backbone,
)
from tests.packs.base.behaviour import INSTALL, INSTALL_AND_REFOCUS
from tests.packs.base.pack import INSTALL_TELESCOPE, MAGNIFICATION, MOUNT_CODE
from tests.packs.base.values import (
    A1,
    A2,
    B1,
    HIGH,
    LOW,
    SCOPED_A2,
    SCOPED_B1,
    SCOPED_C1,
    WIDE_A2,
    WIDE_B1,
    WIDE_C1,
    MountCode,
)

ONE_LURE = replace(ONE_VERSION, lures=1)
TWO_LURES = replace(ONE_VERSION, lures=2)


def _mounts(graph: Graph) -> dict[NodeId, ValueClass]:
    """Each telescope in the graph, with its mount code: its whole anchor."""

    return {
        entity.id: chain[-1].value
        for entity in graph.entity_nodes()
        if (chain := graph.update_chain((entity.id, MOUNT_CODE)))
    }


def _magnifications(graph: Graph, entity: NodeId) -> set[ValueClass]:
    """Every magnification the telescope held in the graph."""

    return {node.value for node in graph.update_chain((entity, MAGNIFICATION))}


def _injected(challenge: Challenge) -> set[NodeId]:
    """The entities the challenge's injections made."""

    return {
        record.new_id
        for injection in challenge.injection_log
        for record in injection.accepted.records
        if isinstance(record, InitEvent)
    }


def _binding_retries(outcome: Challenge | NoCandidateLeft) -> list[Retry]:
    """The construction's binding-level retries, in order."""

    return [
        retry
        for retry in outcome.report.retries
        if retry.level is Level.BINDING
    ]


def test_two_lures_are_injected_where_the_backbone_made_none() -> None:
    base, scope = no_lookalike_backbone()

    for task_seed in range(SEEDS):
        challenge = built(
            base,
            TWO_LURES,
            pack=LOOKALIKE_MAGNIFICATION_ASKED,
            task_seed=task_seed,
        )

        graph = challenge.g_noisy
        mounts = _mounts(graph)
        assert challenge.target_spec.selector.anchor.values[MOUNT_CODE] == A1
        lures = _injected(challenge)
        # A1's two near edits, one per lure.
        assert {mounts[lure] for lure in lures} == {A2, B1}
        assert set(challenge.evaluation_key.lookalikes) == {
            Lookalike(lure, LookalikeOrigin.INJECTED, lure=True)
            for lure in lures
        }
        assert challenge.report.lookalikes == (
            challenge.evaluation_key.lookalikes
        )
        held = _magnifications(graph, scope)
        for lure in lures:
            theirs = _magnifications(graph, lure)
            assert theirs and theirs.isdisjoint(held)
        assert challenge.report.used_slots[SlotKind.INIT] == 2


def test_a_backbone_lure_and_an_injected_one_meet_two_lures() -> None:
    writer = Writer(LOOKALIKE_MAGNIFICATION_ASKED)
    scope = writer.install(1, A1, magnification=LOW)
    twin = writer.install(2, A2, magnification=HIGH)
    base = writer.log

    for task_seed in range(SEEDS):
        challenge = built(
            base,
            TWO_LURES,
            pack=LOOKALIKE_MAGNIFICATION_ASKED,
            task_seed=task_seed,
        )

        # A2's one near edit is A1, which is taken, so only A1 is asked.
        mounts = _mounts(challenge.g_noisy)
        (injected,) = _injected(challenge)
        assert mounts[injected] == B1
        # A set: the key lists lookalikes by creation, and the injected one
        # may be made first.
        assert set(challenge.evaluation_key.lookalikes) == {
            backbone_lookalike(twin, lure=True),
            Lookalike(injected, LookalikeOrigin.INJECTED, lure=True),
        }
        assert not _magnifications(challenge.g_noisy, injected) & (
            _magnifications(challenge.g_noisy, scope)
        )
        assert challenge.report.used_slots[SlotKind.INIT] == 1


def test_a_lure_mirrors_an_install_whose_arc_forces_nothing_after() -> None:
    base, _ = no_lookalike_backbone()
    intents = set()

    for task_seed in range(SEEDS):
        challenge = built(
            base,
            ONE_LURE,
            pack=LOOKALIKE_MAGNIFICATION_ASKED,
            task_seed=task_seed,
        )

        (injection,) = challenge.injection_log
        command = injection.accepted.command
        mirrored = injection.accepted.intent_step
        assert isinstance(command, InitCommand)
        assert mirrored is not None
        assert command.action_type == INSTALL_TELESCOPE
        assert command.links == {}
        # A first step, alone in its group, copied whole.
        assert mirrored.step == 0
        step = LOOKALIKE_MAGNIFICATION_ASKED.intents[mirrored.intent].steps[0]
        assert isinstance(step, LoadedInitStep)
        assert (command.initiator, command.source) == (
            step.initiator,
            step.source,
        )
        assert challenge.report.mirrored == (mirrored,)
        intents.add(mirrored.intent)

    # Installing with a camera forces one, a tail this lure can't carry.
    assert intents == {INSTALL.name, INSTALL_AND_REFOCUS.name}


def test_a_lure_takes_no_value_the_pair_holds_after_its_top_up() -> None:
    base, scope = no_lookalike_backbone()
    one_lure_two_versions = replace(TWO_VERSIONS, lures=1)

    for task_seed in range(SEEDS):
        challenge = built(
            base,
            one_lure_two_versions,
            pack=LOOKALIKE_MAGNIFICATION_ASKED,
            task_seed=task_seed,
        )

        graph = challenge.g_noisy
        held = _magnifications(graph, scope)
        (lure,) = _injected(challenge)
        assert len(held) == 2
        # Of three magnifications, the pair holds two, and the lure the third.
        assert len(_magnifications(graph, lure)) == 1
        assert _magnifications(graph, lure).isdisjoint(held)


def _crowded(
    *taken: MountCode, pack: LoadedPack = WIDE_LOOKALIKE_PACK
) -> tuple[Log, NodeId]:
    """A telescope at A1, and these of its edits taken by telescopes.

    Under `WIDE_LOOKALIKE_PACK` unless named, where A1's near edits are A2,
    B1 and C1. Each telescope taken shares A1's low, so it is no lure of A1,
    and is refocused, so it holds two versions and is no target at one.
    """

    writer = Writer(pack)
    (first, *_) = taken
    scope = writer.install(1, type(first)("A1"), magnification=LOW)
    others = [writer.install(1, mount, magnification=LOW) for mount in taken]
    for other in others:
        writer.refocus(other, 2, HIGH)

    return writer.log, scope


def _near_edits(edits: int) -> BenchmarkConfig:
    """The test config, a lure trying this many near edits."""

    return replace(
        CONFIG, challenge=replace(CONFIG.challenge, near_edits=edits)
    )


def _failed_edits(
    outcome: Challenge | NoCandidateLeft,
) -> list[tuple[Enum, Outcome]]:
    """Each binding-level retry's reason and outcome, in order."""

    retries = _binding_retries(outcome)
    # Another edit changes the injection, which the challenge holds.
    assert all(retry.changes_content for retry in retries)

    return [(retry.reason, retry.outcome) for retry in retries]


def test_a_near_edit_landing_on_a_telescope_is_replaced() -> None:
    base, _ = _crowded(WIDE_A2, WIDE_B1)
    replaced = set()

    for task_seed in range(SEEDS):
        challenge = built(
            base, ONE_LURE, pack=WIDE_LOOKALIKE_PACK, task_seed=task_seed
        )

        (lure,) = _injected(challenge)
        assert _mounts(challenge.g_noisy)[lure] == WIDE_C1
        failed = _failed_edits(challenge)
        # Each edit onto a telescope is retried by the next, and C1 placed.
        assert failed == [(NearEditFailure.SAME_ZONE, Outcome.FAILED)] * (
            len(failed) - 1
        ) + [(NearEditFailure.SAME_ZONE, Outcome.SUCCEEDED)] * bool(failed)
        replaced.add(len(failed))

    # C1 drawn first, second and last.
    assert replaced == {0, 1, 2}


def test_an_edit_onto_a_held_identifier_is_no_try() -> None:
    base, _ = _crowded(SCOPED_A2, SCOPED_B1, pack=SCOPED_LOOKALIKE_PACK)
    # One try: only an edit skipped, not one failed, leaves C1 to reach.
    one_edit = _near_edits(1)

    for task_seed in range(SEEDS):
        challenge = built(
            base,
            ONE_LURE,
            pack=SCOPED_LOOKALIKE_PACK,
            task_seed=task_seed,
            config=one_edit,
        )

        (lure,) = _injected(challenge)
        assert _mounts(challenge.g_noisy)[lure] == SCOPED_C1
        assert _failed_edits(challenge) == []


@pytest.mark.parametrize("near_edits", [3, 2])
def test_a_lure_fails_its_target_after_the_configs_near_edits(
    near_edits: int,
) -> None:
    base, _ = _crowded(WIDE_A2, WIDE_B1, WIDE_C1)

    outcome = construct_challenge(
        base, WIDE_LOOKALIKE_PACK, _near_edits(near_edits), ONE_LURE, 0
    )

    assert isinstance(outcome, NoCandidateLeft)
    assert (
        _failed_edits(outcome)
        == [(NearEditFailure.SAME_ZONE, Outcome.FAILED)] * near_edits
    )


def test_an_edit_the_init_fixes_back_to_the_anchor_is_not_near() -> None:
    # Every install fixes A1, so the edit of A1 the INIT keeps is A1 itself.
    writer = Writer(INSTALLED_AT_A1)
    scope = writer.install(1, A1, magnification=LOW)
    for session in range(2, 5):
        writer.read(scope, session)

    outcome = construct_challenge(
        writer.log, INSTALLED_AT_A1, CONFIG, ONE_LURE, 0
    )

    assert isinstance(outcome, NoCandidateLeft)
    # A1 has two near edits, each tried once.
    assert (
        _failed_edits(outcome)
        == [(NearEditFailure.NOT_NEAR, Outcome.FAILED)] * 2
    )


def test_an_edit_no_point_takes_is_replaced_until_the_last() -> None:
    # Every install fixes low, the value the pair holds, so no INIT is a lure.
    base, _ = no_lookalike_backbone(INSTALLED_AT_LOW)

    outcome = construct_challenge(base, INSTALLED_AT_LOW, CONFIG, ONE_LURE, 0)

    assert isinstance(outcome, NoCandidateLeft)
    # A1 has two near edits, each tried once.
    assert (
        _failed_edits(outcome)
        == [(NearEditFailure.UNPLACED, Outcome.FAILED)] * 2
    )


def test_a_type_no_lure_can_mirror_is_passed_over() -> None:
    base, _ = no_lookalike_backbone(INSTALLED_WITH_A_CAMERA)

    outcome = construct_challenge(
        base, INSTALLED_WITH_A_CAMERA, CONFIG, ONE_LURE, 0
    )

    # Passed over before any edit is tried.
    assert isinstance(outcome, NoCandidateLeft)
    assert _failed_edits(outcome) == []
    # With no lure to make, the same backbone builds.
    built(base, ONE_VERSION, pack=INSTALLED_WITH_A_CAMERA)


def _init_slots(slots: int) -> BenchmarkConfig:
    """The test config with these INIT slots, its grid asking one lure."""

    # A grid of one lure at most needs one INIT slot, but a cell off it may
    # still be asked for.
    grid = replace(CONFIG.grid, lures=(0, 1), hops=(0,))
    challenge = replace(CONFIG.challenge, init_slots=slots)

    return replace(CONFIG, grid=grid, challenge=challenge)


def test_a_cell_asking_more_lures_than_init_slots_builds_none() -> None:
    base, _ = no_lookalike_backbone()

    outcome = construct_challenge(
        base, LOOKALIKE_MAGNIFICATION_ASKED, _init_slots(1), TWO_LURES, 0
    )

    assert isinstance(outcome, NoCandidateLeft)
    assert _failed_edits(outcome) == []
    # One slot short: the two lures fit in two.
    built(
        base,
        TWO_LURES,
        pack=LOOKALIKE_MAGNIFICATION_ASKED,
        config=_init_slots(2),
    )
