from dataclasses import fields, replace

from mbench.challenge.construction import (
    ConflictStep,
    ConstructionReport,
    DecoyConflict,
    LocalTell,
    NoCandidateLeft,
    Provenance,
    Sealing,
    TargetFailure,
    construct_challenge,
)
from mbench.challenge.spec import Status
from mbench.core.records.commands import ConflictingDoubleDisclosureCommand
from mbench.core.regeneration_log import Level
from mbench.task_builder import BackboneDraw
from tests.challenge.building import (
    FEW_SEEDS,
    HOP_LURE_TOP_UP,
    NO_LURE_UPDATES,
    ONE_LURE,
    ONE_VERSION,
    HopLureTopUp,
    built,
    near_edits,
)
from tests.challenge.writer import (
    CONFLICT_DECOYS,
    MAGNIFICATION_ASKED,
    STATUS_CONFLICT_DECOYS,
    WIDE_LOOKALIKE_PACK,
    Writer,
    contestable_scopes,
    crowded,
    magnification_backbone,
)
from tests.packs.base.pack import MAGNIFICATION
from tests.packs.base.values import (
    EXTREME,
    HIGH,
    LOW,
    WIDE_A1,
    WIDE_A2,
    WIDE_B1,
)

# What challenge construction logs per task, item by item, with the report's
# fields that hold each. Backbone draws are the task builder's: one
# construction runs on one backbone, so each draw's report sits on its
# `BackboneDraw`.
LOGGED_PER_TASK: dict[str, tuple[str, ...]] = {
    "candidate counts and filter reasons": ("candidates", "refusals"),
    "the no-injection count": ("no_injection",),
    "refusals by reason and ladder level": (
        "placement_refusals",
        "retries",
        "ladder_levels",
    ),
    "restarts per target": ("restarts",),
    "the intent step each recipe step mirrored": ("mirrored",),
    "injected MUTATEs that left their arc unfinished": ("unfinished_arcs",),
    "the recipe per lure and per decoy": ("lookalikes", "decoys"),
    "origin per lure and per version": ("lookalikes", "version_origins"),
    "within-session positions": ("slot_points",),
    "READ windows": ("read_windows", "read_gaps"),
    "A's share of disclosures": ("disclosures", "injected_disclosures"),
    "decoy conflicts": ("decoy_conflicts",),
    "empty decoy slots": ("empty_slots",),
    "strata": ("stratum",),
    "whether the hop link's role filter reads the asked relation": (
        "hop_filter_reads",
    ),
    "the local-tell record": ("local_tell",),
    "cue_form and any fallback with its reason": (
        "cue_form",
        "cue_fallbacks",
    ),
}


def test_every_field_logged_per_task_is_in_the_report() -> None:
    reported = {field.name for field in fields(ConstructionReport)}

    for item, names in LOGGED_PER_TASK.items():
        assert set(names) <= reported, item
    assert {"generation", "construction"} <= {
        field.name for field in fields(BackboneDraw)
    }


def test_the_local_tell_counts_the_writes_on_each_end_pair() -> None:
    scopes = HopLureTopUp()

    for seed in FEW_SEEDS:
        challenge = built(
            scopes.log,
            HOP_LURE_TOP_UP,
            pack=HopLureTopUp.pack,
            task_seed=seed,
            config=NO_LURE_UPDATES,
        )

        # Two versions of the held pair, one of the lure's far telescope.
        assert challenge.report.local_tell == LocalTell(target=2, lures=(1,))


def test_an_update_the_lure_took_counts_on_its_pair() -> None:
    scopes = HopLureTopUp()
    every_lure_updated = replace(
        NO_LURE_UPDATES,
        challenge=replace(
            NO_LURE_UPDATES.challenge, lure_update_probability=1.0
        ),
    )
    # One version, so the update has the sessions after the far telescope's
    # install to itself.
    one_version = replace(HOP_LURE_TOP_UP, versions=1)

    for seed in FEW_SEEDS:
        challenge = built(
            scopes.log,
            one_version,
            pack=HopLureTopUp.pack,
            task_seed=seed,
            config=every_lure_updated,
        )

        # The far telescope's install, then the update.
        assert challenge.report.local_tell == LocalTell(target=1, lures=(2,))


def test_a_conflicts_two_values_count_as_one_write() -> None:
    base, _ = magnification_backbone()
    conflicting = replace(ONE_VERSION, status=Status.CONFLICTING)

    for seed in FEW_SEEDS:
        challenge = built(
            base, conflicting, pack=MAGNIFICATION_ASKED, task_seed=seed
        )

        # One value, then the conflict's two in one write.
        assert challenge.report.local_tell == LocalTell(2, ())


def test_under_absent_the_target_count_is_the_source_lures() -> None:
    writer = Writer(WIDE_LOOKALIKE_PACK)
    refocused = writer.install(1, WIDE_A1, magnification=LOW)
    once = writer.install(2, WIDE_B1, magnification=HIGH)
    writer.refocus(refocused, 3, EXTREME)
    absent = replace(ONE_LURE, status=Status.ABSENT)

    for seed in FEW_SEEDS:
        challenge = built(
            writer.log, absent, pack=WIDE_LOOKALIKE_PACK, task_seed=seed
        )

        # The cell asks one version, so only the telescope written once can
        # be the source lure; the refocused one is the counted lure.
        key = challenge.evaluation_key
        assert key.absence is not None
        assert key.absence.source_lure == once
        assert challenge.report.local_tell == LocalTell(1, (2,))


def test_a_report_with_nothing_built_has_no_local_tell() -> None:
    # A backbone with no entity has no candidate.
    empty = Writer(WIDE_LOOKALIKE_PACK).log

    outcome = construct_challenge(
        empty, WIDE_LOOKALIKE_PACK, NO_LURE_UPDATES, ONE_LURE, 0
    )

    assert isinstance(outcome, NoCandidateLeft)
    assert outcome.report.local_tell is None
    assert outcome.report.decoy_conflicts == ()


def test_each_candidate_tried_logs_its_restarts() -> None:
    # A1's near edits are A2, B1 and C1, the first two taken: with one try a
    # lure is lost to its draw, and restarts draw it anew.
    base, _ = crowded(WIDE_A2, WIDE_B1)
    restarted = 0

    for seed in range(30):
        outcome = construct_challenge(
            base, WIDE_LOOKALIKE_PACK, near_edits(1, restarts=3), ONE_LURE, seed
        )
        report = outcome.report

        placement_failures = [
            retry
            for retry in report.retries
            if retry.level is Level.TARGET
            and retry.reason is TargetFailure.PLACEMENT_FAILED
        ]
        # A1 is the one candidate, and each failed placement of it restarts
        # it, up to the config's three.
        assert report.restarts == (len(placement_failures),)
        assert report.restarts[0] <= 3
        restarted += report.restarts[0]

    assert restarted


def test_the_report_logs_slot_points_and_each_versions_origin() -> None:
    scopes = HopLureTopUp()

    for seed in FEW_SEEDS:
        challenge = built(
            scopes.log,
            HOP_LURE_TOP_UP,
            pack=HopLureTopUp.pack,
            task_seed=seed,
            config=NO_LURE_UPDATES,
        )
        key = challenge.evaluation_key
        graph = challenge.g_noisy

        # The two injections are the top-up, the held pair's last value, and
        # the lure's camera; each went in the session G_noisy has it in.
        (lure,) = key.lookalikes
        top_up = graph.update_chain((scopes.held, MAGNIFICATION))[-1]
        assert sorted(
            point.session for point in challenge.report.slot_points
        ) == sorted(
            (graph.occurred_in(top_up.id), graph.occurred_in(lure.entity))
        )
        # The install's value, then the top-up's.
        assert challenge.report.version_origins == (
            Provenance.BACKBONE,
            Provenance.INJECTED,
        )


def test_each_decoy_conflict_logs_its_step_session_and_seal() -> None:
    cases = (
        (CONFLICT_DECOYS, Sealing.PAIR),
        (STATUS_CONFLICT_DECOYS, Sealing.ENTITY),
    )
    in_oracle: set[bool] = set()

    for pack, sealing in cases:
        base = contestable_scopes(pack)
        for seed in range(4):
            challenge = built(base, ONE_VERSION, pack=pack, task_seed=seed)
            graph = challenge.g_noisy

            sessions = [
                injection.point.session
                for injection in challenge.injection_log
                if isinstance(
                    injection.accepted.command,
                    ConflictingDoubleDisclosureCommand,
                )
            ]
            assert len(sessions) == 2
            # At hops 0 and no lure, the oracle set is where the held pair's
            # values were said.
            named = challenge.evaluation_key.named
            assert named is not None
            pair = (named, challenge.target_spec.selector.relation)
            said = {
                session
                for node in graph.update_chain(pair)
                for session in (
                    graph.occurred_in(node.id),
                    *graph.mentions(node.id),
                )
            }
            # Both double-disclosure slots take a far telescope's conflict
            # on the asked relation: a magnification seals its pair, a
            # condition, which legality reads, its telescope.
            assert challenge.report.decoy_conflicts == tuple(
                DecoyConflict(
                    ConflictStep.ASKED_RELATION,
                    session,
                    session in said,
                    sealing,
                )
                for session in sessions
            )
            in_oracle.update(session in said for session in sessions)

    # Some conflicts share a session with the held pair, some don't.
    assert in_oracle == {True, False}
