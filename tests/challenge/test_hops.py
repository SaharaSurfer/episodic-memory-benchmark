from dataclasses import replace

import pytest

from mbench.challenge.construction import (
    FilterReason,
    Hop,
    Lookalike,
    LookalikeOrigin,
    NoCandidateLeft,
    RecipeName,
    candidates,
    construct_challenge,
)
from mbench.challenge.spec import ChallengeSpec
from mbench.core.folds.graph import fold_trace
from mbench.core.records.commands import MutateCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import InitEvent, Log
from mbench.packs.spec import Direction, LoadedPack
from tests.challenge.building import (
    CONFIG,
    ONE_VERSION,
    SEEDS,
    TWO_VERSIONS,
    built,
    judged,
    refused,
)
from tests.challenge.writer import (
    LOOKALIKE_CAMERA_MODEL_ASKED,
    NAMED_CAMERA_CONDITION_ASKED,
    NAMED_CAMERA_MAGNIFICATION_ASKED,
    NAMED_CAMERA_PACK,
    PACK,
    STACKED_CAMERA_PACK,
    STATED_CAMERA_PACK,
    THIRD_MODEL_CAMERA_MODEL_ASKED,
    Writer,
)
from tests.packs.base.behaviour import ATTACH, SCOPE
from tests.packs.base.pack import (
    CAMERA,
    CONDITION,
    MAGNIFICATION,
    MIRROR_SIZE,
    MODEL,
    MOUNT_CODE,
    MOUNTED_ON,
    OPTICS,
    TELESCOPE,
)
from tests.packs.base.values import (
    A1,
    A2,
    HIGH,
    LOW,
    NAMED_PINHOLE,
    NAMED_REFLEX,
    NORTH,
    OBSERVING,
    P1,
    P2,
    PINHOLE,
    R1,
    REFLEX,
    REFRACTOR,
    SOUTH,
    THIRD_PINHOLE,
    THIRD_RANGEFINDER,
    THIRD_REFLEX,
)

ONE_HOP = replace(ONE_VERSION, hops=1)
TWO_VERSIONS_ONE_HOP = replace(TWO_VERSIONS, hops=1)
# Back from a telescope to the camera mounted on it: walked back, a hop
# names the type it reaches, not the one it leaves.
TO_ITS_CAMERA = Hop(MOUNTED_ON, Direction.BACKWARD, CAMERA)
# From a camera to the telescope it is mounted on.
TO_ITS_TELESCOPE = Hop(MOUNTED_ON, Direction.FORWARD, TELESCOPE)
# The filter an attach names for its telescope: in use, with no camera.
SCOPE_FILTER = f"{ATTACH.name}.{SCOPE}"


def _lookalikes(
    base: Log, pack: LoadedPack, named: NodeId, relation: str
) -> tuple[Lookalike, ...]:
    """The lookalikes of the candidate asking the camera's relation."""

    graph = fold_trace(base.records, pack)
    (candidate,) = (
        candidate
        for candidate in candidates(base, graph, pack, 1)
        if candidate.named == named
        and candidate.path == (TO_ITS_CAMERA,)
        and candidate.holder.relation == relation
    )

    return candidate.lookalikes


def _twin_cameras() -> tuple[Log, NodeId, NodeId, NodeId]:
    """Two lookalike telescopes with a camera each, of different models.

    Return the log, the first telescope, the second and its camera.
    """

    writer = Writer(LOOKALIKE_CAMERA_MODEL_ASKED)
    scope = writer.install(1, A1)
    writer.attach(scope, 2, model=PINHOLE)
    twin = writer.install(3, A2)
    twin_camera = writer.attach(twin, 4, model=REFLEX)

    return writer.log, scope, twin, twin_camera


def test_a_backward_hop_names_the_telescope_and_reads_gold_on_its_camera() -> (
    None
):
    writer = Writer()
    scope = writer.install(1, NORTH)
    writer.attach(scope, 2)

    challenge = built(writer.log, ONE_HOP)

    selector = challenge.target_spec.selector
    assert selector.anchor.type == "TELESCOPE"
    assert dict(selector.anchor.values) == {MOUNT_CODE: NORTH}
    assert selector.path == (TO_ITS_CAMERA,)
    assert selector.relation == OPTICS
    # The camera takes its optics from the telescope's lens when mounted.
    assert challenge.evaluation_key.gold == REFRACTOR
    assert challenge.evaluation_key.evidence == (2,)


def test_a_forward_hop_names_the_camera_and_reads_gold_on_its_telescope() -> (
    None
):
    writer = Writer(NAMED_CAMERA_CONDITION_ASKED)
    scope = writer.install(1, NORTH)
    writer.attach(scope, 3, model=NAMED_REFLEX)

    challenge = built(writer.log, ONE_HOP, pack=NAMED_CAMERA_CONDITION_ASKED)

    selector = challenge.target_spec.selector
    assert selector.anchor.type == "CAMERA"
    assert dict(selector.anchor.values) == {MODEL: NAMED_REFLEX}
    assert selector.path == (TO_ITS_TELESCOPE,)
    assert selector.relation == CONDITION
    assert challenge.evaluation_key.gold == OBSERVING
    # Gold was written at the install, and the link only at the attach.
    assert challenge.evaluation_key.evidence == (1, 3)


def test_a_backward_hop_to_one_of_two_cameras_is_refused_as_forking() -> None:
    writer = Writer()
    scope = writer.install(1)
    first = writer.attach(scope, 2)
    writer.attach(scope, 3, model=REFLEX)

    outcome = construct_challenge(writer.log, PACK, CONFIG, ONE_HOP, 0)

    # The telescope's one asked path, to its cameras' optics, forks; the
    # rest ask an unasked relation or name a camera.
    assert isinstance(outcome, NoCandidateLeft)
    assert refused(outcome.report)[FilterReason.PATH_FORKS] == 2
    reasons = judged(writer.log, ONE_HOP)
    assert reasons[scope, (TO_ITS_CAMERA,), OPTICS] is FilterReason.PATH_FORKS
    # From either camera, the hop forward reaches its one telescope.
    assert reasons[first, (TO_ITS_TELESCOPE,), MIRROR_SIZE] is (
        FilterReason.NOT_NAMEABLE
    )


def test_askable_reads_the_holders_relation_and_nameable_the_named_type() -> (
    None
):
    writer = Writer()
    scope = writer.install(1)
    camera = writer.attach(scope, 2)

    reasons = judged(writer.log, ONE_HOP)

    # Named, the telescope; asked, the camera's relations.
    assert reasons[scope, (TO_ITS_CAMERA,), MODEL] is FilterReason.NOT_ASKABLE
    assert reasons[scope, (TO_ITS_CAMERA,), OPTICS] is None
    # A camera is never named, though its telescope's relations are asked.
    assert reasons[camera, (TO_ITS_TELESCOPE,), CONDITION] is (
        FilterReason.NOT_NAMEABLE
    )
    assert reasons[camera, (TO_ITS_TELESCOPE,), MOUNT_CODE] is (
        FilterReason.NOT_ASKABLE
    )


def test_the_versions_rows_read_the_holders_pair() -> None:
    writer = Writer(NAMED_CAMERA_PACK)
    scope = writer.install(1, magnification=LOW)
    writer.refocus(scope, 2, HIGH)
    camera = writer.attach(scope, 2, model=NAMED_PINHOLE)

    reasons = judged(writer.log, ONE_HOP, NAMED_CAMERA_PACK)

    # The telescope's magnification holds two values, its mirror size one.
    assert reasons[camera, (TO_ITS_TELESCOPE,), MAGNIFICATION] is (
        FilterReason.TOO_MANY_VERSIONS
    )
    assert reasons[camera, (TO_ITS_TELESCOPE,), MIRROR_SIZE] is None


def test_a_top_up_lands_on_the_holders_pair() -> None:
    pack = NAMED_CAMERA_MAGNIFICATION_ASKED
    writer = Writer(pack)
    scope = writer.install(1, magnification=LOW)
    writer.attach(scope, 2, model=NAMED_PINHOLE)
    writer.repair(scope, 3)

    challenge = built(writer.log, TWO_VERSIONS_ONE_HOP, pack=pack)

    (top_up,) = challenge.injection_log
    command = top_up.accepted.command
    assert isinstance(command, MutateCommand)
    assert command.referent == scope
    assert challenge.target_spec.selector.path == (TO_ITS_TELESCOPE,)
    assert challenge.g_noisy.versions((scope, MAGNIFICATION)) == 2
    assert challenge.evaluation_key.gold == command.value


def test_the_report_holds_whether_the_hop_links_filter_reads_the_relation() -> (
    None
):
    pack = NAMED_CAMERA_CONDITION_ASKED
    filtered = Writer(pack)
    scope = filtered.install(1)
    filtered.attach(scope, 2, model=NAMED_PINHOLE, scope_filter=SCOPE_FILTER)
    unfiltered = Writer(pack)
    unfiltered.attach(unfiltered.install(1), 2, model=NAMED_PINHOLE)

    with_filter = built(filtered.log, ONE_HOP, pack=pack).report
    without_filter = built(unfiltered.log, ONE_HOP, pack=pack).report
    at_hops_0 = built(filtered.log, ONE_VERSION, pack=pack).report

    # The filter asks for a telescope in use: it reads the condition asked.
    assert with_filter.hop_filter_reads is True
    assert without_filter.hop_filter_reads is False
    # At hops 0 no link is walked.
    assert at_hops_0.hop_filter_reads is None


def test_a_hop_links_filter_reads_only_the_relations_it_names() -> None:
    writer = Writer(NAMED_CAMERA_PACK)
    scope = writer.install(1)
    camera = writer.attach(
        scope, 2, model=NAMED_PINHOLE, scope_filter=SCOPE_FILTER
    )
    graph = fold_trace(writer.log.records, NAMED_CAMERA_PACK)

    reads = {
        candidate.holder.relation: candidate.hop_filter_reads
        for candidate in candidates(writer.log, graph, NAMED_CAMERA_PACK, 1)
        if candidate.named == camera
    }

    # In use, and no live camera on it: the telescope's status only.
    assert reads[CONDITION] is True
    assert reads[MIRROR_SIZE] is False
    assert reads[MAGNIFICATION] is False


def test_a_lookalikes_path_ending_on_another_value_is_a_lure() -> None:
    base, scope, twin, twin_camera = _twin_cameras()
    pack = LOOKALIKE_CAMERA_MODEL_ASKED

    # The twin's camera is another model, but takes the same optics.
    assert _lookalikes(base, pack, scope, MODEL) == (
        Lookalike(twin, LookalikeOrigin.BACKBONE, lure=True, end=twin_camera),
    )
    assert _lookalikes(base, pack, scope, OPTICS) == (
        Lookalike(twin, LookalikeOrigin.BACKBONE, lure=False, end=twin_camera),
    )
    assert judged(base, ONE_HOP, pack)[scope, (TO_ITS_CAMERA,), MODEL] is (
        FilterReason.TOO_MANY_LURES
    )


def test_a_lookalike_whose_path_reaches_no_entity_is_no_lure() -> None:
    writer = Writer(LOOKALIKE_CAMERA_MODEL_ASKED)
    scope = writer.install(1, A1)
    writer.attach(scope, 2, model=PINHOLE)
    # No camera is mounted on it. A fork, too, leaves no one end.
    bare = writer.install(3, A2)

    lookalikes = _lookalikes(
        writer.log, LOOKALIKE_CAMERA_MODEL_ASKED, scope, MODEL
    )

    assert lookalikes == (
        Lookalike(bare, LookalikeOrigin.BACKBONE, lure=False, end=None),
    )


def test_a_hops_1_cell_whose_lures_the_backbone_made_builds() -> None:
    base, _, _, _ = _twin_cameras()
    one_lure = replace(ONE_HOP, lures=1)

    challenge = built(base, one_lure, pack=LOOKALIKE_CAMERA_MODEL_ASKED)

    # Either telescope's camera model, the other's being its lure.
    assert challenge.target_spec.selector.path == (TO_ITS_CAMERA,)
    assert challenge.target_spec.selector.relation == MODEL
    (lookalike,) = challenge.evaluation_key.lookalikes
    assert lookalike.lure
    assert lookalike.origin is LookalikeOrigin.BACKBONE


def test_a_hops_1_target_short_of_its_lures_gets_one_injected() -> None:
    pack = THIRD_MODEL_CAMERA_MODEL_ASKED
    writer = Writer(pack)
    scope = writer.install(1, A1)
    writer.attach(scope, 2, model=THIRD_PINHOLE)
    twin = writer.install(3, A2)
    writer.attach(twin, 4, model=THIRD_REFLEX)
    two_lures = replace(ONE_HOP, lures=2)

    for task_seed in range(SEEDS):
        challenge = built(writer.log, two_lures, pack=pack, task_seed=task_seed)

        # The other telescope's camera is one lure; the second has a camera
        # made with it. By origin: the key lists them by creation, and the
        # injected one may be made first.
        lookalikes = challenge.evaluation_key.lookalikes
        assert len(lookalikes) == 2
        by_origin = {lookalike.origin: lookalike for lookalike in lookalikes}
        backbone = by_origin[LookalikeOrigin.BACKBONE]
        injected = by_origin[LookalikeOrigin.INJECTED]
        assert backbone.lure
        assert backbone.recipe is None
        assert injected.lure
        assert injected.recipe is RecipeName.LURE_FRESH_HOLDER

        # Each camera model is an anchor, so the lure's camera takes the
        # third.
        assert injected.end is not None
        (camera,) = (
            record
            for injection in challenge.injection_log
            for record in injection.accepted.records
            if isinstance(record, InitEvent) and record.new_id == injected.end
        )
        assert camera.writes[MODEL] == THIRD_RANGEFINDER


@pytest.mark.parametrize("spec", [ONE_VERSION, ONE_HOP], ids=str)
def test_gate_fixed_refuses_nothing_and_is_counted_at_zero(
    spec: ChallengeSpec,
) -> None:
    writer = Writer()
    scope = writer.install(1)
    writer.attach(scope, 2)

    report = built(writer.log, spec).report

    assert report.refusals[FilterReason.GATE_FIXED] == 0
    assert set(report.refusals) == set(FilterReason)


def test_a_filter_named_after_another_command_is_still_read() -> None:
    writer = Writer(NAMED_CAMERA_PACK)
    scope = writer.install(1)
    # A command naming no filter comes between the install and the attach.
    writer.read(scope, 2)
    camera = writer.attach(
        scope, 2, model=NAMED_PINHOLE, scope_filter=SCOPE_FILTER
    )
    graph = fold_trace(writer.log.records, NAMED_CAMERA_PACK)

    reads = {
        candidate.holder.relation: candidate.hop_filter_reads
        for candidate in candidates(writer.log, graph, NAMED_CAMERA_PACK, 1)
        if candidate.named == camera
    }

    assert reads[CONDITION] is True


def test_a_backward_hop_reads_the_filter_its_holder_named() -> None:
    writer = Writer(STATED_CAMERA_PACK)
    scope = writer.install(1)
    camera = writer.attach(scope, 2, scope_filter=SCOPE_FILTER)
    graph = fold_trace(writer.log.records, STATED_CAMERA_PACK)

    reads = {
        (candidate.holder.entity, candidate.holder.relation): (
            candidate.hop_filter_reads
        )
        for candidate in candidates(writer.log, graph, STATED_CAMERA_PACK, 1)
        if candidate.named == scope
    }

    # Back from the telescope to its camera, which wrote the link and named
    # the filter: in use, with no live camera on it. That reads the
    # camera's condition, and none of its other relations.
    assert reads[camera, CONDITION] is True
    assert reads[camera, OPTICS] is False


def test_a_lookalike_whose_hop_lands_on_another_type_is_no_lure() -> None:
    writer = Writer(STACKED_CAMERA_PACK)
    scope = writer.install(1, NORTH, magnification=LOW)
    south = writer.install(1, SOUTH, magnification=LOW)
    named = writer.attach(scope, 2, model=P1)
    # A near camera is mounted on a camera, not a telescope, which holds a
    # magnification of its own that the held pair never did.
    carrier = writer.attach(south, 2, model=R1, magnification=HIGH)
    near = writer.attach(carrier, 3, model=P2)
    graph = fold_trace(writer.log.records, STACKED_CAMERA_PACK)

    (candidate,) = (
        candidate
        for candidate in candidates(writer.log, graph, STACKED_CAMERA_PACK, 1)
        if candidate.named == named
        and candidate.holder.relation == MAGNIFICATION
    )

    # Its path reaches a camera, where the question asks a telescope's.
    assert candidate.holder.entity == scope
    assert near in {lookalike.entity for lookalike in candidate.lookalikes}
    assert all(not lookalike.lure for lookalike in candidate.lookalikes)
    assert candidate.lure_values == frozenset()
