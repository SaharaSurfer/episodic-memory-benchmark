from dataclasses import fields, replace

import pytest

from mbench.challenge.construction import (
    Challenge,
    Edit,
    FalseAnchorRelation,
    FilterReason,
    LureRelation,
    NoCandidateLeft,
    TargetFailure,
    TargetSpec,
    construct_challenge,
)
from mbench.challenge.cue import CueForm
from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.core.folds.graph import Graph
from mbench.core.records.ids import NodeId
from mbench.core.records.log import Log
from mbench.core.regeneration_log import Level, Outcome, Retry, Stage
from mbench.core.values.protocol import ValueClass
from mbench.packs.spec import LoadedPack
from tests.challenge.building import (
    CONFIG,
    EVENTS_ALONE,
    ONE_VERSION,
    SEEDS,
    TWO_VERSIONS,
    built,
    refused,
)
from tests.challenge.writer import (
    LOOKALIKE_MAGNIFICATION_ASKED,
    PACK,
    WIDE_LOOKALIKE_PACK,
    Writer,
    magnification_backbone,
)
from tests.packs.base.pack import MOUNT_CODE
from tests.packs.base.values import (
    A1,
    A2,
    B1,
    HIGH,
    LOW,
    WIDE_A1,
    WIDE_A2,
    WIDE_B1,
    WIDE_B2,
    WIDE_C1,
    WIDE_D8,
    WIDE_D9,
    MountCode,
)

ABSENT = replace(ONE_VERSION, status=Status.ABSENT)


def _telescopes(
    pack: LoadedPack, *mounts: tuple[MountCode, ValueClass]
) -> tuple[Log, list[NodeId]]:
    """A telescope per (mount, magnification), each in a session of its own."""

    writer = Writer(pack)
    scopes = [
        writer.install(session, mount, magnification=magnification)
        for session, (mount, magnification) in enumerate(mounts, start=1)
    ]

    return writer.log, scopes


def _asked_mount(challenge: Challenge) -> ValueClass:
    """The mount code the challenge's question names."""

    return challenge.target_spec.selector.anchor.values[MOUNT_CODE]


def _source_lure(challenge: Challenge) -> NodeId:
    """The entity the absent challenge's anchor was perturbed from."""

    absence = challenge.evaluation_key.absence
    assert absence is not None

    return absence.source_lure


def _mounts(graph: Graph) -> dict[NodeId, ValueClass]:
    """Each telescope in the graph, with its mount code: its whole anchor."""

    return {
        entity.id: chain[-1].value
        for entity in graph.entity_nodes()
        if (chain := graph.update_chain((entity.id, MOUNT_CODE)))
    }


def _target_retries(outcome: Challenge | NoCandidateLeft) -> list[Retry]:
    """The construction's target-level retries, in order."""

    return [
        retry for retry in outcome.report.retries if retry.level is Level.TARGET
    ]


def _failed_perturbations(
    outcome: Challenge | NoCandidateLeft,
) -> list[Retry]:
    """The target-level retries of an anchor left no legal edit, in order."""

    return [
        retry
        for retry in _target_retries(outcome)
        if retry.reason is TargetFailure.NO_LEGAL_PERTURBATION
    ]


def _perturbation_failed() -> Retry:
    """The record of a target given up for want of a legal edit."""

    return Retry(
        Stage.CHALLENGE_CONSTRUCTION,
        Level.TARGET,
        TargetFailure.NO_LEGAL_PERTURBATION,
        Outcome.FAILED,
        changes_content=True,
    )


def _asked_refusals(
    outcome: Challenge | NoCandidateLeft,
) -> dict[FilterReason, int]:
    """The filter's refusals of the asked relation: all but `not_askable`."""

    refusals = refused(outcome.report)
    refusals.pop(FilterReason.NOT_ASKABLE, None)

    return refusals


def _room_for_a_top_up() -> Log:
    """Telescopes at A1 and D9, read in sessions after, so a top-up has room.

    Under `WIDE_LOOKALIKE_PACK`, both always have a legal edit.
    """

    writer = Writer(WIDE_LOOKALIKE_PACK)
    scope = writer.install(1, WIDE_A1)
    far = writer.install(1, WIDE_D9)
    for session in range(2, 5):
        writer.read(far if session % 2 else scope, session)

    return writer.log


def test_an_absent_challenge_is_the_answerable_one_re_bound_to_no_one() -> None:
    base = _room_for_a_top_up()
    absent_cell = replace(TWO_VERSIONS, status=Status.ABSENT)

    for task_seed in range(SEEDS):
        answerable, absent = (
            built(base, cell, pack=WIDE_LOOKALIKE_PACK, task_seed=task_seed)
            for cell in (TWO_VERSIONS, absent_cell)
        )

        assert absent.injection_log
        assert absent.injection_log == answerable.injection_log
        assert absent.merged_log == answerable.merged_log
        assert absent.origins == answerable.origins
        assert absent.g_noisy == answerable.g_noisy
        # The telescope the answerable question names is the one re-bound.
        mounts = _mounts(absent.g_noisy)
        (named,) = (
            scope
            for scope, mount in mounts.items()
            if mount == _asked_mount(answerable)
        )
        assert _source_lure(absent) == named
        assert _asked_mount(absent) not in mounts.values()
        assert absent.evaluation_key.gold is None
        assert absent.evaluation_key.evidence == ()


def test_an_absent_target_spec_has_the_shape_of_the_answerable_ones() -> None:
    base = _room_for_a_top_up()
    answerable_cell = replace(TWO_VERSIONS, mode=Mode.DATED)
    absent_cell = replace(answerable_cell, status=Status.ABSENT)

    # The fields compared below are all a target spec has.
    assert [field.name for field in fields(TargetSpec)] == ["selector", "cue"]

    forms = set()
    for task_seed in range(SEEDS):
        answerable, absent = (
            built(
                base,
                cell,
                pack=WIDE_LOOKALIKE_PACK,
                task_seed=task_seed,
                config=EVENTS_ALONE,
            ).target_spec
            for cell in (answerable_cell, absent_cell)
        )

        # Only the anchor's values tell the two apart: the cue's form, date
        # and cue target are the answerable one's.
        anchor = answerable.selector.anchor
        assert absent.selector.anchor.values.keys() == anchor.values.keys()
        assert absent.selector == replace(
            answerable.selector,
            anchor=replace(anchor, values=absent.selector.anchor.values),
        )
        assert absent.cue == answerable.cue
        assert absent.cue is not None
        forms.add(absent.cue.form)

    # The draw reaches the own event, the form whose entity the re-bind
    # would otherwise give away.
    assert CueForm.EVENT_OWN in forms


@pytest.mark.parametrize(
    ("magnification", "cell"),
    [(LOW, ABSENT), (HIGH, replace(ABSENT, lures=1))],
    ids=["uncounted", "counted-lure"],
)
def test_an_edit_in_another_telescopes_same_zone_is_not_used(
    magnification: ValueClass, cell: ChallengeSpec
) -> None:
    # A1's edits are A2 and B1, and A2 is taken, even when it is A1's lure;
    # A2's one edit, A1, is taken, so only the A1 telescope can be asked
    # about.
    base, (scope, _) = _telescopes(
        LOOKALIKE_MAGNIFICATION_ASKED, (A1, LOW), (A2, magnification)
    )

    for task_seed in range(SEEDS):
        challenge = built(
            base,
            cell,
            pack=LOOKALIKE_MAGNIFICATION_ASKED,
            task_seed=task_seed,
        )

        assert _source_lure(challenge) == scope
        assert _asked_mount(challenge) == B1


def test_an_edit_whose_near_zone_holds_an_uncounted_telescope_is_not_used() -> (
    None
):
    # B2 is no lookalike of A1 but is near A1's edits A2 and B1, so only C1
    # is legal; and B2's edits, A2 and B1, are both near A1, which is no
    # lookalike of B2.
    base, (scope, _) = _telescopes(
        WIDE_LOOKALIKE_PACK, (WIDE_A1, LOW), (WIDE_B2, LOW)
    )

    for task_seed in range(SEEDS):
        challenge = built(
            base, ABSENT, pack=WIDE_LOOKALIKE_PACK, task_seed=task_seed
        )

        assert _source_lure(challenge) == scope
        assert _asked_mount(challenge) == WIDE_C1


def test_a_crowded_anchor_is_refused_by_the_filter_and_never_built() -> None:
    # A1, A2 and B1 crowd each other: every edit of one is held, or near a
    # telescope that is no lure of it. D9's edit, D8, is near nothing.
    base, (*_, far) = _telescopes(
        WIDE_LOOKALIKE_PACK,
        (WIDE_A1, LOW),
        (WIDE_A2, LOW),
        (WIDE_B1, LOW),
        (WIDE_D9, LOW),
    )

    for task_seed in range(SEEDS):
        challenge = built(
            base, ABSENT, pack=WIDE_LOOKALIKE_PACK, task_seed=task_seed
        )

        assert _source_lure(challenge) == far
        assert _asked_mount(challenge) == WIDE_D8
        assert _asked_refusals(challenge) == {
            FilterReason.NO_LEGAL_NEAR_EDIT: 3
        }
        assert _failed_perturbations(challenge) == []


def test_no_candidate_is_kept_where_no_mount_code_has_a_lookalike() -> None:
    base, _ = magnification_backbone()

    outcome = construct_challenge(base, PACK, CONFIG, ABSENT, 0)

    assert isinstance(outcome, NoCandidateLeft)
    refusals = refused(outcome.report)
    assert FilterReason.NO_LEGAL_NEAR_EDIT in refusals, refusals
    assert sum(refusals.values()) == outcome.report.candidates
    assert _failed_perturbations(outcome) == []


def test_a_backbone_lure_near_the_only_free_edit_leaves_it_legal() -> None:
    # A1's edits are A2, B1 and C1: B1 is taken, A2 is near B2, which is no
    # lookalike of A1, and C1 is near B1, A1's one lookalike. B1 holds
    # another magnification, so it is A1's lure, and C1 is legal only
    # because the lure is counted.
    base, (scope, *_) = _telescopes(
        WIDE_LOOKALIKE_PACK, (WIDE_A1, LOW), (WIDE_B1, HIGH), (WIDE_B2, LOW)
    )
    one_lure = replace(ABSENT, lures=1)

    for task_seed in range(SEEDS):
        challenge = built(
            base, one_lure, pack=WIDE_LOOKALIKE_PACK, task_seed=task_seed
        )

        assert _source_lure(challenge) == scope
        assert _asked_mount(challenge) == WIDE_C1


def test_an_anchor_with_a_legal_edit_only_on_the_base_still_fails_late() -> (
    None
):
    # Only C1 of A1's edits is legal on the base, B2 being near the others;
    # an injected lure of A1 made at C1 leaves it none on G_noisy.
    base, (scope, _) = _telescopes(
        WIDE_LOOKALIKE_PACK, (WIDE_A1, LOW), (WIDE_B2, LOW)
    )
    one_lure = replace(ABSENT, lures=1)
    failed = 0

    for task_seed in range(SEEDS):
        outcome = construct_challenge(
            base, WIDE_LOOKALIKE_PACK, CONFIG, one_lure, task_seed
        )

        # B2's edits, A2 and B1, are both near A1, which is no lure of it.
        assert _asked_refusals(outcome) == {FilterReason.NO_LEGAL_NEAR_EDIT: 1}
        failures = _failed_perturbations(outcome)

        # A1 is the one candidate kept, so with its edit gone none is left.
        if failures:
            assert isinstance(outcome, NoCandidateLeft), outcome
            assert failures == [_perturbation_failed()]
            failed += 1
        else:
            assert isinstance(outcome, Challenge), outcome
            assert _source_lure(outcome) == scope
            assert _asked_mount(outcome) == WIDE_C1

    # A lure is made at C1 on some draws, and elsewhere on others.
    assert 0 < failed < SEEDS


def test_the_key_records_the_source_lure_and_each_lures_relation() -> None:
    # Each is the other's lure on the magnification. A1's legal edits are
    # A2, far from the B1 lure, and C1, near it; B1's are B2, far from the
    # A1 lure, and C1, near it. Every legal edit's relation to the lure:
    relations: dict[ValueClass, FalseAnchorRelation] = {
        WIDE_A2: FalseAnchorRelation.FAR,
        WIDE_B2: FalseAnchorRelation.FAR,
        WIDE_C1: FalseAnchorRelation.NEAR,
    }
    base, scopes = _telescopes(
        WIDE_LOOKALIKE_PACK, (WIDE_A1, LOW), (WIDE_B1, HIGH)
    )
    one_lure = replace(ABSENT, lures=1)
    false_mounts = set()

    for task_seed in range(SEEDS):
        challenge = built(
            base, one_lure, pack=WIDE_LOOKALIKE_PACK, task_seed=task_seed
        )

        absence = challenge.evaluation_key.absence
        assert absence is not None
        (lure,) = (scope for scope in scopes if scope != absence.source_lure)
        false_mount = _asked_mount(challenge)
        assert absence.edit == Edit(MOUNT_CODE, false_mount)
        assert absence.lure_relations == (
            LureRelation(lure, relations[false_mount]),
        )
        false_mounts.add(false_mount)

    # A lure in the false anchor's near zone doesn't make the edit illegal.
    assert WIDE_C1 in false_mounts
