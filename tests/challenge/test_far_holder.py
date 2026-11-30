from dataclasses import replace
from enum import Enum

import pytest

from mbench.challenge.construction import (
    Challenge,
    FarHolderFailure,
    FilterReason,
    LookalikeOrigin,
    NearEditFailure,
    NoCandidateLeft,
    PlacementRefusal,
    RecipeName,
    SlotKind,
    construct_challenge,
)
from mbench.challenge.spec import ChallengeSpec
from mbench.config import BenchmarkConfig
from mbench.core.records.commands import MutateCommand, ReadCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import InitEvent, Log
from mbench.core.regeneration_log import Level, Outcome
from mbench.core.values.protocol import ValueClass
from mbench.packs.spec import LoadedPack
from tests.challenge.building import (
    NO_LURE_UPDATES,
    ONE_LURE,
    SEEDS,
    TWO_VERSIONS,
    built,
    failed_edits,
    refused,
    retries_at,
)
from tests.challenge.writer import (
    FAR_MOUNT_NAMED_CAMERA_MAGNIFICATION_ASKED,
    LOW_SCOPE_NAMED_CAMERA_MAGNIFICATION_ASKED,
    NEAR_MOUNT_NAMED_CAMERA_MAGNIFICATION_ASKED,
    NEAR_NAMED_CAMERA_MAGNIFICATION_ASKED,
    REFOCUSED_NAMED_CAMERA_MAGNIFICATION_ASKED,
    SHARED_SCOPE_NAMED_CAMERA_MAGNIFICATION_ASKED,
    UNMOUNTABLE_NAMED_CAMERA_MAGNIFICATION_ASKED,
    UNNAMED_SCOPE_NAMED_CAMERA_MAGNIFICATION_ASKED,
    UNTAILED_LOW_SCOPE_NAMED_CAMERA_MAGNIFICATION_ASKED,
    Writer,
)
from tests.packs.base.behaviour import ATTACH
from tests.packs.base.pack import (
    ATTACH_CAMERA,
    MAGNIFICATION,
    MODEL,
    MOUNTED_ON,
)
from tests.packs.base.shapes import (
    CAMERA_ON_FAR_TELESCOPE,
    CAMERA_ON_FRESH_TELESCOPE,
)
from tests.packs.base.values import (
    A1,
    A2,
    B1,
    C9,
    EAST,
    HIGH,
    LOW,
    NORTH,
    P1,
    P2,
    R1,
    SOUTH,
    Z9,
    FarMountCode,
    MountCode,
)

ONE_HOP_LURE = replace(ONE_LURE, hops=1)
TWO_HOPS_1_LURES = replace(ONE_HOP_LURE, lures=2)
# Every lure updated, and a failed target never placed anew.
EVERY_LURE_UPDATED = replace(
    NO_LURE_UPDATES,
    challenge=replace(
        NO_LURE_UPDATES.challenge, lure_update_probability=1.0, restarts=0
    ),
)


def _far_holders(holders: int) -> BenchmarkConfig:
    """The test config, no lure updated, a lure trying this many holders."""

    return replace(
        NO_LURE_UPDATES,
        challenge=replace(NO_LURE_UPDATES.challenge, far_holders=holders),
    )


def _installed(
    pack: LoadedPack,
    others: tuple[tuple[MountCode, ValueClass], ...],
    *,
    mount: MountCode = NORTH,
) -> tuple[Writer, NodeId, dict[MountCode, NodeId]]:
    """A telescope at low, and others with the mounts and values given.

    All installed in session 1. Return the writer, the held telescope and
    the others by mount.
    """

    writer = Writer(pack)
    held = writer.install(1, mount, magnification=LOW)
    others_by_mount = {
        other: writer.install(1, other, magnification=magnification)
        for other, magnification in others
    }

    return writer, held, others_by_mount


def _named_on(
    writer: Writer,
    held: NodeId,
    *,
    last: int = 7,
    refocused: ValueClass | None = None,
) -> Log:
    """The log with a P1 camera on the held telescope, read to the last.

    Refocused, the held telescope moves to that value before the reads.
    """

    writer.attach(held, 2, model=P1)
    if refocused is not None:
        writer.refocus(held, 3, refocused)
    for session in range(3, last + 1):
        writer.read(held, session)

    return writer.log


def _built_over_seeds(
    base: Log,
    pack: LoadedPack,
    config: BenchmarkConfig = NO_LURE_UPDATES,
    spec: ChallengeSpec = ONE_HOP_LURE,
) -> list[Challenge]:
    """The challenge each task seed builds on the base."""

    return [
        built(base, spec, pack=pack, task_seed=task_seed, config=config)
        for task_seed in range(SEEDS)
    ]


def _far_tries(challenge: Challenge) -> list[tuple[Enum, Outcome]]:
    """Each binding retry of a far holder, the fallback included."""

    return [
        (reason, outcome)
        for reason, outcome in failed_edits(challenge)
        if isinstance(reason, FarHolderFailure)
    ]


def test_a_hops_1_lure_links_to_a_far_holder_the_backbone_made() -> None:
    pack = NEAR_NAMED_CAMERA_MAGNIFICATION_ASKED
    writer, held, others = _installed(pack, ((SOUTH, HIGH),))
    base = _named_on(writer, held)
    far = others[SOUTH]

    for challenge in _built_over_seeds(base, pack):
        (lookalike,) = challenge.evaluation_key.lookalikes
        assert lookalike.lure
        assert lookalike.origin is LookalikeOrigin.INJECTED
        assert lookalike.recipe is RecipeName.LURE_FAR_HOLDER
        assert lookalike.end == far
        assert challenge.report.lookalikes == (lookalike,)

        # One INIT, the camera, a near edit of P1's, mirroring the attach.
        (injection,) = challenge.injection_log
        assert injection.slot.kind is SlotKind.INIT
        (camera, *_) = injection.accepted.records
        assert isinstance(camera, InitEvent)
        assert camera.action_type == ATTACH_CAMERA
        assert camera.new_id == lookalike.entity
        assert camera.writes[MODEL] in {P2, R1}
        assert dict(camera.links) == {MOUNTED_ON: far}
        step = injection.accepted.intent_step
        assert step is not None
        assert (step.intent, step.step) == (ATTACH.name, 0)
        # No far holder failed, so none was retried.
        assert _far_tries(challenge) == []


def test_a_lure_takes_a_fresh_holder_where_no_arc_mounts_on_a_far_one() -> None:
    # The far telescope would take the lure, but no intent starts by
    # mounting a camera on a telescope that exists.
    pack = UNMOUNTABLE_NAMED_CAMERA_MAGNIFICATION_ASKED
    assert CAMERA_ON_FAR_TELESCOPE not in pack.enabled_recipes
    writer, held, others = _installed(pack, ((SOUTH, HIGH),))
    base = _named_on(writer, held)

    for challenge in _built_over_seeds(base, pack):
        (lookalike,) = challenge.evaluation_key.lookalikes
        assert lookalike.recipe is RecipeName.LURE_FRESH_HOLDER
        assert lookalike.end not in {held, others[SOUTH]}
        # The camera and a new telescope, and no far holder tried.
        assert len(challenge.injection_log) == 2
        assert _far_tries(challenge) == []


def test_a_holder_near_the_held_one_is_never_chosen() -> None:
    pack = NEAR_MOUNT_NAMED_CAMERA_MAGNIFICATION_ASKED
    # A2 and B1 look like the held A1; C9 is far from it. No other may be
    # A1 itself: no two telescopes share a zone.
    writer, held, others = _installed(
        pack, ((A2, HIGH), (B1, HIGH), (C9, HIGH)), mount=A1
    )
    base = _named_on(writer, held)

    for challenge in _built_over_seeds(base, pack):
        (lookalike,) = challenge.evaluation_key.lookalikes
        assert lookalike.recipe is RecipeName.LURE_FAR_HOLDER
        assert lookalike.end == others[C9]


@pytest.mark.parametrize(
    "pack",
    [
        # The lure's telescope is in its own same zone, which keeps it out
        # before its path does.
        NEAR_NAMED_CAMERA_MAGNIFICATION_ASKED,
        # A telescope with no anchor is in no zone, its own included, so
        # only its path keeps it out.
        UNNAMED_SCOPE_NAMED_CAMERA_MAGNIFICATION_ASKED,
    ],
    ids=["named_scopes", "unnamed_scopes"],
)
def test_a_holder_on_a_lures_path_is_never_chosen(pack: LoadedPack) -> None:
    # The backbone's lure, a P2 camera, ends on the far telescope at high.
    writer, held, others = _installed(pack, ((SOUTH, HIGH),))
    lures_scope = others[SOUTH]
    writer.attach(lures_scope, 2, model=P2)
    base = _named_on(writer, held)

    for challenge in _built_over_seeds(base, pack, spec=TWO_HOPS_1_LURES):
        # The injected lure takes a holder of its own, made with it.
        lookalikes = challenge.evaluation_key.lookalikes
        (backbone,) = (
            lookalike
            for lookalike in lookalikes
            if lookalike.origin is LookalikeOrigin.BACKBONE
        )
        (injected,) = (
            lookalike
            for lookalike in lookalikes
            if lookalike.origin is LookalikeOrigin.INJECTED
        )
        assert backbone.end == lures_scope
        assert injected.recipe is RecipeName.LURE_FRESH_HOLDER
        assert injected.end != lures_scope


def test_a_holder_whose_value_is_the_held_one_is_skipped() -> None:
    pack = NEAR_NAMED_CAMERA_MAGNIFICATION_ASKED
    # SOUTH holds the held low; EAST holds high, which it never held.
    writer, held, others = _installed(pack, ((SOUTH, LOW), (EAST, HIGH)))
    base = _named_on(writer, held)

    for challenge in _built_over_seeds(base, pack):
        (lookalike,) = challenge.evaluation_key.lookalikes
        assert lookalike.recipe is RecipeName.LURE_FAR_HOLDER
        assert lookalike.end == others[EAST]


def test_a_holder_whose_value_is_an_older_version_of_the_held_is_skipped() -> (
    None
):
    # Refocused to high, the held telescope held both low and high, so
    # neither far telescope is usable. Nine mount codes leave a fresh
    # telescope one of its own.
    pack = FAR_MOUNT_NAMED_CAMERA_MAGNIFICATION_ASKED
    writer, held, _ = _installed(
        pack,
        ((FarMountCode("B2"), LOW), (FarMountCode("C3"), HIGH)),
        mount=FarMountCode("A1"),
    )
    base = _named_on(writer, held, refocused=HIGH)

    for challenge in _built_over_seeds(
        base, pack, spec=replace(TWO_VERSIONS, hops=1, lures=1)
    ):
        (lookalike,) = challenge.evaluation_key.lookalikes
        assert lookalike.recipe is RecipeName.LURE_FRESH_HOLDER
        # Skipped, neither was tried: the lure fell back at once.
        assert _far_tries(challenge) == [
            (FarHolderFailure.FELL_BACK_TO_FRESH_HOLDER, Outcome.SUCCEEDED)
        ]


def _unattachable_beside(
    codes: tuple[str, ...],
    pack: LoadedPack = LOW_SCOPE_NAMED_CAMERA_MAGNIFICATION_ASKED,
) -> tuple[Log, dict[MountCode, NodeId]]:
    """The named camera's log, with far telescopes at high beside it.

    A camera is attached only to a telescope at low, so each far telescope
    fails as a holder. Return the log and the far telescopes by mount.
    """

    writer, held, others = _installed(
        pack,
        tuple((FarMountCode(code), HIGH) for code in codes),
        mount=FarMountCode("A1"),
    )

    return _named_on(writer, held), others


# Four far telescopes, none a camera may be attached to.
UNATTACHABLE_CODES = ("B2", "C3", "D4", "E5")


def test_with_no_usable_far_holder_the_lure_takes_a_fresh_one() -> None:
    pack = LOW_SCOPE_NAMED_CAMERA_MAGNIFICATION_ASKED
    base, others = _unattachable_beside(UNATTACHABLE_CODES)

    for challenge in _built_over_seeds(base, pack):
        (lookalike,) = challenge.evaluation_key.lookalikes
        assert lookalike.recipe is RecipeName.LURE_FRESH_HOLDER
        assert lookalike.end not in others.values()


@pytest.mark.parametrize("holders", [0, 1, 3])
def test_a_lure_tries_the_configs_far_holders_then_falls_back(
    holders: int,
) -> None:
    pack = LOW_SCOPE_NAMED_CAMERA_MAGNIFICATION_ASKED
    base, _ = _unattachable_beside(UNATTACHABLE_CODES)

    for challenge in _built_over_seeds(
        base, pack, config=_far_holders(holders)
    ):
        # Each holder fails, then the fallback builds.
        assert _far_tries(challenge) == [
            (FarHolderFailure.HOLDER_UNPLACED, Outcome.FAILED)
        ] * holders + [
            (FarHolderFailure.FELL_BACK_TO_FRESH_HOLDER, Outcome.SUCCEEDED)
        ]


@pytest.mark.parametrize("holders", [0, 1, 3])
def test_a_lure_no_far_holder_takes_has_no_fresh_one_to_fall_back_on(
    holders: int,
) -> None:
    pack = UNTAILED_LOW_SCOPE_NAMED_CAMERA_MAGNIFICATION_ASKED
    assert CAMERA_ON_FAR_TELESCOPE in pack.enabled_recipes
    assert CAMERA_ON_FRESH_TELESCOPE not in pack.enabled_recipes
    base, _ = _unattachable_beside(UNATTACHABLE_CODES, pack)

    # In one attempt, so each try is listed once.
    config = _far_holders(holders)
    config = replace(config, challenge=replace(config.challenge, restarts=0))

    outcome = construct_challenge(base, pack, config, ONE_HOP_LURE, 0)

    # A far holder may take the lure, so the filter keeps the named camera.
    assert isinstance(outcome, NoCandidateLeft)
    assert FilterReason.NO_LURE_RECIPE not in refused(outcome.report)
    assert len(outcome.report.read_windows) == 1
    # Each holder fails, and the fallback fails with no near edit tried.
    assert failed_edits(outcome) == [
        (FarHolderFailure.HOLDER_UNPLACED, Outcome.FAILED)
    ] * holders + [(FarHolderFailure.FELL_BACK_TO_FRESH_HOLDER, Outcome.FAILED)]


def test_a_far_holders_reasons_count_apart_from_a_near_edits() -> None:
    # Both are binding retries, and the regeneration log refuses two
    # reasons of one value at one level.
    far = {reason.value for reason in FarHolderFailure}
    near = {reason.value for reason in NearEditFailure}

    assert far.isdisjoint(near)


def test_a_holder_with_a_source_already_may_take_a_lure() -> None:
    # A camera may join one already on a telescope. The lure's hop leaves
    # it, and no path walks back from a far holder, so a second source on
    # one forks no hop.
    pack = SHARED_SCOPE_NAMED_CAMERA_MAGNIFICATION_ASKED
    writer, held, others = _installed(pack, ((SOUTH, HIGH),))
    far = others[SOUTH]
    # A camera like no other on SOUTH: a far sibling, on no lure's path.
    writer.attach(far, 2, model=Z9)
    base = _named_on(writer, held)

    for challenge in _built_over_seeds(base, pack):
        (lookalike,) = challenge.evaluation_key.lookalikes
        assert lookalike.recipe is RecipeName.LURE_FAR_HOLDER
        assert lookalike.end == far


def test_a_far_holders_lure_update_moves_the_holders_pair_on() -> None:
    # A telescope may be refocused any time, so the far one may be too.
    pack = REFOCUSED_NAMED_CAMERA_MAGNIFICATION_ASKED
    writer, held, others = _installed(pack, ((SOUTH, HIGH),))
    far = others[SOUTH]
    writer.attach(held, 2, model=P1)
    for session in range(3, 9):
        writer.read(held, session)
        # The backbone reads the far telescope mid-scenario.
        if session == 5:
            writer.read(far, session)

    challenges = _built_over_seeds(writer.log, pack, config=EVERY_LURE_UPDATED)
    for challenge in challenges:
        (lookalike,) = challenge.evaluation_key.lookalikes
        assert lookalike.recipe is RecipeName.LURE_FAR_HOLDER
        assert lookalike.end == far
        _, update = challenge.injection_log
        command = update.accepted.command
        assert isinstance(command, MutateCommand)
        assert command.referent == far
        # After the backbone's READ of the pair, which it would make untrue.
        accepted = challenge.merged_log.accepted
        (read_at,) = (
            index
            for index, each in enumerate(accepted)
            if isinstance(each.command, ReadCommand)
            and each.command.entity == far
        )
        (update_at,) = (
            index
            for index, each in enumerate(accepted)
            if each is update.accepted
        )
        assert update_at > read_at
        chain = challenge.g_noisy.update_chain((far, MAGNIFICATION))
        values = [node.value for node in chain]
        assert values[0] == HIGH
        assert len(values) == 2
        assert LOW not in values

    # A point before the READ is refused for its read window, not left to
    # the replay to catch.
    reasons = {
        retry.reason
        for challenge in challenges
        for retry in retries_at(challenge, Level.SESSION)
    }
    assert PlacementRefusal.READ_WINDOW in reasons
    assert PlacementRefusal.DOWNSTREAM_REPLAY not in reasons
