from collections import Counter
from dataclasses import replace
from functools import cache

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
from mbench.core.records.commands import MutateCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import InitEvent, IntentStep, Log
from mbench.core.regeneration_log import Level, Outcome
from mbench.core.values.protocol import Zone
from mbench.packs.spec import LoadedPack
from tests.challenge.building import (
    CONFIG,
    NO_LURE_UPDATES,
    ONE_LURE,
    ONE_VERSION,
    SEEDS,
    built,
    failed_edits,
    near_edits,
    refused,
    retries_at,
)
from tests.challenge.writer import (
    COPIED_MODEL_MAGNIFICATION_ASKED,
    LOOKALIKE_CAMERA_MODEL_ASKED,
    NEAR_MOUNT_NAMED_CAMERA_MAGNIFICATION_ASKED,
    NEAR_NAMED_CAMERA_MAGNIFICATION_ASKED,
    UNTAILED_CAMERA_MODEL_ASKED,
    WIDE_LOOKALIKE_CAMERA_MODEL_ASKED,
    WIDE_MOUNT_NAMED_CAMERA_MAGNIFICATION_ASKED,
    Writer,
    named_camera,
)
from tests.packs.base.behaviour import INSTALL_AND_ATTACH
from tests.packs.base.pack import (
    ATTACH_CAMERA,
    INSTALL_TELESCOPE,
    MAGNIFICATION,
    MODEL,
    MOUNT_CODE,
    MOUNTED_ON,
)
from tests.packs.base.values import (
    A1,
    A2,
    B1,
    C9,
    LOW,
    P2,
    PINHOLE,
    R1,
    REFLEX,
    WIDE_A1,
    WIDE_A2,
    WIDE_B1,
    WIDE_C1,
    WIDE_D8,
    WIDE_D9,
    MountCode,
    WideMountCode,
)

ONE_HOP = replace(ONE_VERSION, hops=1)
ONE_HOP_LURE = replace(ONE_LURE, hops=1)
# Every lure updated, and a failed target never placed anew.
EVERY_LURE_UPDATED = replace(
    CONFIG,
    challenge=replace(
        CONFIG.challenge, lure_update_probability=1.0, restarts=0
    ),
)


def _one_camera(
    pack: LoadedPack = LOOKALIKE_CAMERA_MODEL_ASKED,
    *,
    mount: MountCode = A1,
    crowd: tuple[MountCode, ...] = (),
) -> Log:
    """The log of a telescope with a pinhole camera, and those beside it."""

    writer = Writer(pack)
    scope = writer.install(1, mount)
    for other in crowd:
        writer.install(1, other)
    writer.attach(scope, 2, model=PINHOLE)
    # Sessions for a lure and the camera its install forces.
    for session in range(3, 8):
        writer.read(scope, session)

    return writer.log


def _made(challenge: Challenge) -> dict[NodeId, InitEvent]:
    """Every entity the injections made, with the INIT that made it."""

    return {
        record.new_id: record
        for injection in challenge.injection_log
        for record in injection.accepted.records
        if isinstance(record, InitEvent)
    }


def _steps(challenge: Challenge) -> list[IntentStep]:
    """The intent step each injection mirrors, in placement order."""

    steps = [
        injection.accepted.intent_step for injection in challenge.injection_log
    ]
    assert all(step is not None for step in steps)

    return [step for step in steps if step is not None]


@cache
def _backward_lures() -> tuple[Challenge, ...]:
    """Per task seed, the one-lure hops 1 challenge on the one camera."""

    base = _one_camera()

    return tuple(
        built(
            base,
            ONE_HOP_LURE,
            pack=LOOKALIKE_CAMERA_MODEL_ASKED,
            task_seed=task_seed,
            config=NO_LURE_UPDATES,
        )
        for task_seed in range(SEEDS)
    )


def test_a_hops_1_lure_is_a_new_lookalike_with_a_new_camera_of_its_own() -> (
    None
):
    for challenge in _backward_lures():
        # Every camera takes its telescope's optics, so only the model can
        # differ on a lure's camera.
        assert challenge.target_spec.selector.relation == MODEL
        (lookalike,) = challenge.evaluation_key.lookalikes
        assert lookalike.lure
        assert lookalike.origin is LookalikeOrigin.INJECTED
        assert lookalike.recipe is RecipeName.LURE_FRESH_HOLDER
        assert challenge.report.lookalikes == (lookalike,)

        assert lookalike.end is not None
        made = _made(challenge)
        telescope, camera = made[lookalike.entity], made[lookalike.end]
        assert telescope.action_type == INSTALL_TELESCOPE
        assert telescope.writes[MOUNT_CODE] in {A2, B1}
        # The camera is the holder, made on the lure, off the pinhole held.
        assert camera.action_type == ATTACH_CAMERA
        assert dict(camera.links) == {MOUNTED_ON: lookalike.entity}
        assert camera.writes[MODEL] == REFLEX


def test_the_camera_both_inits_mirror_is_placed_once_as_the_arcs_tail() -> None:
    for challenge in _backward_lures():
        # The recipe's second INIT is the arc's forced tail, not a camera
        # beside it: two injections in all.
        first, second = challenge.injection_log
        instance = first.accepted.intent_step
        assert instance is not None
        assert [first.accepted.intent_step, second.accepted.intent_step] == [
            IntentStep(INSTALL_AND_ATTACH.name, 0, instance.instance),
            IntentStep(INSTALL_AND_ATTACH.name, 1, instance.instance),
        ]
        # The camera follows its telescope within the arc's window.
        assert 1 <= second.point.session - first.point.session <= 2
        assert [first.slot.kind, second.slot.kind] == [SlotKind.INIT] * 2
        assert challenge.report.used_slots[SlotKind.INIT] == 2


def test_a_hops_1_lure_fails_its_target_after_the_configs_near_edits() -> None:
    # Telescopes take A1's every near edit.
    base = _one_camera(
        WIDE_LOOKALIKE_CAMERA_MODEL_ASKED,
        mount=WIDE_A1,
        crowd=(WIDE_A2, WIDE_B1, WIDE_C1),
    )
    # Short of the three edits A1 has, so the config's number counts.
    edits = 2

    outcome = construct_challenge(
        base,
        WIDE_LOOKALIKE_CAMERA_MODEL_ASKED,
        near_edits(edits),
        ONE_HOP_LURE,
        0,
    )

    assert isinstance(outcome, NoCandidateLeft)
    # The camera's model and optics are each tried, and each lure fails.
    tried = len(outcome.report.read_windows)
    assert tried == 2
    assert failed_edits(outcome) == [
        (NearEditFailure.SAME_ZONE, Outcome.FAILED)
    ] * (edits * tried)


def test_a_hops_1_cell_short_of_a_lure_no_arc_makes_has_no_candidate() -> None:
    base = _one_camera(UNTAILED_CAMERA_MODEL_ASKED)

    outcome = construct_challenge(
        base, UNTAILED_CAMERA_MODEL_ASKED, NO_LURE_UPDATES, ONE_HOP_LURE, 0
    )

    # No install forces a camera, so the pack makes no lure of a telescope
    # with a camera of its own: the filter keeps no telescope, and nothing
    # is tried.
    assert isinstance(outcome, NoCandidateLeft)
    assert refused(outcome.report)[FilterReason.NO_LURE_RECIPE] == 2
    assert outcome.report.read_windows == ()
    # With no lure to make, the same backbone builds.
    built(base, ONE_HOP, pack=UNTAILED_CAMERA_MODEL_ASKED)


def test_a_forward_hop_lure_is_a_new_camera_on_a_new_telescope() -> None:
    base = named_camera()

    for task_seed in range(SEEDS):
        challenge = built(
            base,
            ONE_HOP_LURE,
            pack=NEAR_NAMED_CAMERA_MAGNIFICATION_ASKED,
            task_seed=task_seed,
            config=NO_LURE_UPDATES,
        )

        assert challenge.target_spec.selector.relation == MAGNIFICATION
        (lookalike,) = challenge.evaluation_key.lookalikes
        assert lookalike.lure
        assert lookalike.recipe is RecipeName.LURE_FRESH_HOLDER
        assert lookalike.end is not None
        made = _made(challenge)
        camera, telescope = made[lookalike.entity], made[lookalike.end]
        # The camera is the lure, a near edit of P1's, on its new telescope.
        assert camera.action_type == ATTACH_CAMERA
        assert camera.writes[MODEL] in {P2, R1}
        assert dict(camera.links) == {MOUNTED_ON: lookalike.end}
        # The telescope is the holder, off the low held.
        assert telescope.action_type == INSTALL_TELESCOPE
        assert telescope.writes[MAGNIFICATION] != LOW

        # The link leaves the camera, so the telescope is made first.
        first, second = challenge.injection_log
        assert first.accepted.records[0] == telescope
        assert second.accepted.records[0] == camera
        assert [step.step for step in _steps(challenge)] == [0, 1]


def test_a_holder_whose_lure_falls_past_the_last_session_is_dropped() -> None:
    # Read to session 3 only: a telescope made late leaves its camera's
    # window past the last session, and no lure on it.
    base = named_camera(last=3)

    for task_seed in range(SEEDS):
        challenge = built(
            base,
            ONE_HOP_LURE,
            pack=NEAR_NAMED_CAMERA_MAGNIFICATION_ASKED,
            task_seed=task_seed,
            config=NO_LURE_UPDATES,
        )

        # Such a holder is placed anew, never kept bare.
        (lookalike,) = challenge.evaluation_key.lookalikes
        assert lookalike.lure
        assert len(_made(challenge)) == 2


def test_a_camera_whose_lures_would_copy_its_anchor_has_no_candidate() -> None:
    # A camera's model, its anchor, is copied from its telescope, so a new
    # camera's is no edit of the named one's.
    base = named_camera(COPIED_MODEL_MAGNIFICATION_ASKED)

    outcome = construct_challenge(
        base, COPIED_MODEL_MAGNIFICATION_ASKED, NO_LURE_UPDATES, ONE_HOP_LURE, 0
    )

    # The pack makes no lure of a camera, far holder or fresh one: the
    # filter keeps no camera, and nothing is tried.
    assert isinstance(outcome, NoCandidateLeft)
    assert refused(outcome.report)[FilterReason.NO_LURE_RECIPE] == 1
    assert outcome.report.read_windows == ()
    # With no lure to make, the same backbone builds.
    built(base, ONE_HOP, pack=COPIED_MODEL_MAGNIFICATION_ASKED)


def test_a_hops_1_lures_update_moves_its_holders_pair_on() -> None:
    base = named_camera(last=8)

    for task_seed in range(SEEDS):
        challenge = built(
            base,
            ONE_HOP_LURE,
            pack=NEAR_NAMED_CAMERA_MAGNIFICATION_ASKED,
            task_seed=task_seed,
            config=EVERY_LURE_UPDATED,
        )

        (lookalike,) = challenge.evaluation_key.lookalikes
        assert lookalike.end is not None
        *_, update = challenge.injection_log
        assert update.slot.kind is SlotKind.UPDATE
        command = update.accepted.command
        # On the holder's pair, not the lure's: a camera holds no
        # magnification.
        assert isinstance(command, MutateCommand)
        assert command.referent == lookalike.end
        chain = challenge.g_noisy.update_chain((lookalike.end, MAGNIFICATION))
        assert len(chain) == 2
        # Neither version is the low held, so the lure stays one.
        assert LOW not in {node.value for node in chain}


def _refused_close(
    outcome: Challenge | NoCandidateLeft, *, placed: bool
) -> int:
    """How many points were refused for a close anchor.

    A point is refused for a close anchor or for a tail that does not
    replay. Each refusal is a session retry that fails into the next, but
    the last where the lure was placed.
    """

    refusals = outcome.report.placement_refusals
    assert set(refusals) <= {
        PlacementRefusal.ANCHOR_TOO_CLOSE,
        PlacementRefusal.DOWNSTREAM_REPLAY,
    }
    retries = retries_at(outcome, Level.SESSION)
    assert Counter(retry.reason for retry in retries) == refusals
    assert all(retry.changes_content for retry in retries)
    assert [retry.outcome for retry in retries] == [
        (
            Outcome.SUCCEEDED
            if placed and index == len(retries) - 1
            else Outcome.FAILED
        )
        for index in range(len(retries))
    ]

    return refusals.get(PlacementRefusal.ANCHOR_TOO_CLOSE, 0)


def test_a_fresh_holder_is_never_made_near_the_held_one() -> None:
    pack = NEAR_MOUNT_NAMED_CAMERA_MAGNIFICATION_ASKED
    base = named_camera(pack, mount=A1)
    refusals = 0

    for task_seed in range(SEEDS):
        challenge = built(
            base,
            ONE_HOP_LURE,
            pack=pack,
            task_seed=task_seed,
            config=NO_LURE_UPDATES,
        )

        (lookalike,) = challenge.evaluation_key.lookalikes
        assert lookalike.recipe is RecipeName.LURE_FRESH_HOLDER
        assert lookalike.end is not None
        # A2 and B1 look like the held A1, so the new telescope is at C9:
        # else it would be a lookalike of the holder the key doesn't list.
        telescope = _made(challenge)[lookalike.end]
        assert telescope.writes[MOUNT_CODE] == C9

        refusals += _refused_close(challenge, placed=True)

    # Three codes in four are close, so some seed draws one.
    assert refusals > 0


def test_a_lure_whose_every_fresh_holder_is_close_fails_its_edits() -> None:
    # C9 holds the held low, so it is no far holder, and takes the one far
    # code: every new telescope would look like A1, or be C9 itself.
    pack = NEAR_MOUNT_NAMED_CAMERA_MAGNIFICATION_ASKED
    base = named_camera(pack, mount=A1, crowd=(C9,))

    outcome = construct_challenge(base, pack, NO_LURE_UPDATES, ONE_HOP_LURE, 0)

    assert isinstance(outcome, NoCandidateLeft)
    assert _refused_close(outcome, placed=False) > 0
    # The far holder falls back to a fresh one, and every edit of the lure
    # finds no point.
    assert set(failed_edits(outcome)) == {
        (FarHolderFailure.FELL_BACK_TO_FRESH_HOLDER, Outcome.FAILED),
        (NearEditFailure.UNPLACED, Outcome.FAILED),
    }


def test_a_second_lures_fresh_holder_is_far_from_the_firsts() -> None:
    pack = WIDE_MOUNT_NAMED_CAMERA_MAGNIFICATION_ASKED
    # D8 looks only like D9, so five codes are far from the held one; of
    # those, A1 looks like A2, B1 and C1, and B2 like A2 and B1.
    base = named_camera(pack, mount=WIDE_D8)

    for task_seed in range(SEEDS):
        challenge = built(
            base,
            replace(ONE_HOP_LURE, lures=2),
            pack=pack,
            task_seed=task_seed,
            config=NO_LURE_UPDATES,
        )

        made = _made(challenge)
        mounts = []
        for lookalike in challenge.evaluation_key.lookalikes:
            assert lookalike.recipe is RecipeName.LURE_FRESH_HOLDER
            assert lookalike.end is not None
            mount = made[lookalike.end].writes[MOUNT_CODE]
            assert isinstance(mount, WideMountCode)
            mounts.append(mount)
        # Each far from the held D8, and the two far from each other.
        first, second = mounts
        assert {first, second}.isdisjoint({WIDE_D8, WIDE_D9})
        assert second.zone(first) is Zone.FAR
