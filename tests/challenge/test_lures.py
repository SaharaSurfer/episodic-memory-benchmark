from dataclasses import replace

from mbench.challenge.construction import (
    Challenge,
)
from mbench.core.records.ids import NodeId
from tests.challenge.building import (
    ONE_VERSION,
    SEEDS,
    TWO_VERSIONS,
    backbone_lookalike,
    built,
)
from tests.challenge.writer import (
    LOOKALIKE_MAGNIFICATION_ASKED,
    LOOKALIKE_PACK,
    twin_backbone,
)
from tests.packs.base.pack import MAGNIFICATION, MOUNT_CODE
from tests.packs.base.values import A1, EXTREME

ONE_LURE = replace(ONE_VERSION, lures=1)


def _the_other(challenge: Challenge, scope: NodeId, twin: NodeId) -> NodeId:
    """The one of the two twins the challenge doesn't name."""

    named = challenge.target_spec.selector.anchor.values[MOUNT_CODE]

    return twin if named == A1 else scope


def test_a_pair_whose_backbone_lures_meet_the_cell_injects_nothing() -> None:
    base, scope, twin = twin_backbone()

    for task_seed in range(SEEDS):
        # Only the magnification is asked, where each twin is the other's
        # lure.
        challenge = built(
            base,
            ONE_LURE,
            pack=LOOKALIKE_MAGNIFICATION_ASKED,
            task_seed=task_seed,
        )

        other = _the_other(challenge, scope, twin)
        assert challenge.target_spec.selector.relation == MAGNIFICATION
        assert challenge.injection_log == ()
        assert challenge.evaluation_key.lookalikes == (
            backbone_lookalike(other, lure=True),
        )
        assert challenge.report.lookalikes == (
            backbone_lookalike(other, lure=True),
        )


def test_the_key_lists_a_lookalike_that_is_no_lure() -> None:
    base, scope, twin = twin_backbone()

    challenge = built(base, ONE_VERSION, pack=LOOKALIKE_PACK)

    # Each magnification has a lure, so the pair asked is one where the two
    # telescopes agree.
    selector = challenge.target_spec.selector
    other = _the_other(challenge, scope, twin)
    assert selector.relation != MAGNIFICATION
    assert challenge.evaluation_key.lookalikes == (
        backbone_lookalike(other, lure=False),
    )


def test_only_candidates_meeting_the_cells_lures_need_no_injection() -> None:
    base, _, _ = twin_backbone()

    challenge = built(base, ONE_LURE, pack=LOOKALIKE_PACK)

    # The two magnifications; the pairs with no lure are short of the cell.
    assert challenge.report.no_injection == 2


def test_a_top_up_takes_no_value_a_lure_holds() -> None:
    base, _, _ = twin_backbone(room=True)
    one_lure_two_versions = replace(TWO_VERSIONS, lures=1)

    for task_seed in range(SEEDS):
        challenge = built(
            base,
            one_lure_two_versions,
            pack=LOOKALIKE_PACK,
            task_seed=task_seed,
        )

        # Low is one twin's and high the other's, so only one value of
        # three is off both the pair and its lure.
        assert challenge.evaluation_key.gold == EXTREME
        assert len(challenge.injection_log) == 1
