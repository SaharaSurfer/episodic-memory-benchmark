from mbench.config import Band
from mbench.core.legality.predicate import Refusal
from mbench.core.records.log import Log
from mbench.packs.loader import load
from mbench.scenario.catalogue import (
    CatalogueReport,
    Dead,
    Scenario,
    Spread,
    TierLengths,
    catalogue,
    render,
)
from mbench.scenario.key import ScenarioKey
from mbench.scenario.report import (
    ArcOutcome,
    ArcStepReport,
    GenerationReport,
    GroupTally,
    SchedulingReason,
    SessionReport,
    SkipReason,
    StepRefusal,
)
from tests.challenge.writer import REFOCUSED_AFTER_ATTACHING
from tests.packs.base.behaviour import (
    ATTACH,
    INSTALL,
    INSTALL_AND_ATTACH,
    INSTALL_AND_REFOCUS,
    REPAIR_AND_RETURN,
    REPAIR_OR_RETIRE,
    RETURN_FROM_REPAIR,
    SEND_FOR_REPAIR,
    SYNTHETIC_PACK,
    unweighted,
    without_intent,
)
from tests.packs.base.pack import (
    CONDITION,
    MOUNT_CODE,
    REFOCUS_TELESCOPE,
    TELESCOPE,
)
from tests.packs.base.shapes import TELESCOPE_WITH_FRESH_CAMERA, load_disabling
from tests.scenario.scripted import (
    WIDE,
    Due,
    First,
    generate_in_band,
    uncapped,
)

PACK = load(SYNTHETIC_PACK)

SHORT = Band(2, 5)
LONG = Band(5, 9)

FIRST_KEY = ScenarioKey(1, num_sessions=2)
SECOND_KEY = ScenarioKey(2, num_sessions=2)


def _session(index: int, tier: int, length: int) -> SessionReport:
    """A session of the short or long tier that said `length`."""

    band = (SHORT, LONG)[tier]
    return SessionReport(
        index,
        tier,
        band,
        length,
        shortfall=max(0, band.low - length),
        forced_overshoot=0,
    )


# Two hand-made scenarios over the synthetic pack's intents. The numbers
# are bookkeeping only: the catalogue reads each line on its own, so they
# need not add up to a run the generator could make.
# - `install_telescope` runs, in the second scenario only; `send_for_repair`
#   never passes a dry run; `return_from_repair` passes, in the second
#   only, but never fits; `attach_camera` fits but is never picked;
#   `install_and_attach` is never even tried (no tally).
# - `repair_and_return` runs, and its return is dropped once for a failed
#   gate and once when the scenario ended.
# - `repair_or_retire` runs; its decision passes, in the second only, but
#   never fits.
# - `install_and_refocus` runs, its refocus is never reached.
FIRST = GenerationReport(
    key=FIRST_KEY,
    sessions=(_session(1, 0, 3), _session(2, 1, 1)),
    refusals={
        (SEND_FOR_REPAIR.name, Refusal.GATE_FAILED): 2,
        (REPAIR_AND_RETURN.name, StepRefusal.DATE_INFEASIBLE): 1,
        (INSTALL.name, StepRefusal.DATE_INFEASIBLE): 4,
    },
    arc_steps=(
        ArcStepReport(
            REPAIR_AND_RETURN.name,
            1,
            1,
            ArcOutcome.DROPPED,
            1,
            Refusal.GATE_FAILED,
        ),
        ArcStepReport(
            REPAIR_OR_RETIRE.name,
            2,
            1,
            ArcOutcome.SKIPPED,
            None,
            SkipReason.ROLE_UNBOUND,
        ),
    ),
    blocked_one_ofs={(REPAIR_OR_RETIRE.name, 1): 1},
    step_groups={
        (INSTALL.name, 0): GroupTally(6, 2, 2, 0),
        (SEND_FOR_REPAIR.name, 0): GroupTally(2, 0, 0, 0),
        (RETURN_FROM_REPAIR.name, 0): GroupTally(1, 0, 0, 0),
        (ATTACH.name, 0): GroupTally(1, 1, 1, 0),
        (REPAIR_AND_RETURN.name, 0): GroupTally(2, 1, 1, 1),
        (REPAIR_AND_RETURN.name, 1): GroupTally(1, 0, 0, 0),
        (REPAIR_OR_RETIRE.name, 0): GroupTally(1, 1, 1, 1),
        (REPAIR_OR_RETIRE.name, 1): GroupTally(1, 0, 0, 0),
        (INSTALL_AND_REFOCUS.name, 0): GroupTally(1, 1, 1, 1),
    },
)
SECOND = GenerationReport(
    key=SECOND_KEY,
    sessions=(_session(1, 1, 7), _session(2, 0, 9)),
    refusals={(SEND_FOR_REPAIR.name, Refusal.GATE_FAILED): 1},
    arc_steps=(
        ArcStepReport(
            REPAIR_AND_RETURN.name,
            3,
            1,
            ArcOutcome.DROPPED,
            2,
            Refusal.GATE_FAILED,
        ),
        ArcStepReport(
            REPAIR_AND_RETURN.name,
            4,
            1,
            ArcOutcome.DROPPED,
            None,
            SchedulingReason.SCENARIO_ENDED,
        ),
    ),
    blocked_one_ofs={(REPAIR_OR_RETIRE.name, 1): 2},
    step_groups={
        (INSTALL.name, 0): GroupTally(1, 1, 1, 1),
        (SEND_FOR_REPAIR.name, 0): GroupTally(1, 0, 0, 0),
        (RETURN_FROM_REPAIR.name, 0): GroupTally(1, 1, 0, 0),
        (REPAIR_AND_RETURN.name, 0): GroupTally(2, 2, 2, 2),
        (REPAIR_AND_RETURN.name, 1): GroupTally(1, 0, 0, 0),
        (REPAIR_OR_RETIRE.name, 1): GroupTally(2, 2, 0, 0),
    },
)

HEADINGS = (
    "Backbone length per tier",
    "Intents never started",
    "Step groups never run",
    "Refusals per intent and reason",
    "date_infeasible refusals of arc starts",
    "Due steps dropped per intent, step and reason",
    "one_of steps with an alternative blocked",
    "Sessions that ended short per tier",
    "Arcs ended scenario_ended per intent and step",
    "Chain lengths per num_sessions level, type and relation",
    "Injection recipes disabled per binding type or MUTATE",
)


BATCH = [(FIRST_KEY, Log(), FIRST), (SECOND_KEY, Log(), SECOND)]


def test_backbone_length_is_spread_per_tier_with_its_share_in_band() -> None:
    report = catalogue(BATCH, PACK)

    # Short: 3 (in), 9 (over); long: 1 (short), 7 (in).
    assert report.lengths == {
        0: TierLengths(Spread(count=2, min=3, median=6.0, max=9), in_band=0.5),
        1: TierLengths(Spread(count=2, min=1, median=4.0, max=7), in_band=0.5),
    }


def test_sessions_that_ended_short_are_counted_per_tier() -> None:
    report = catalogue(BATCH, PACK)

    assert report.short_sessions == {0: 0, 1: 1}


def test_an_intent_never_legal_and_one_never_fitting_land_apart() -> None:
    report = catalogue(BATCH, PACK)

    # The install never ran in the first scenario, but did in the second;
    # the return from repair passed only in the second, so never fit.
    assert report.never_started == {
        SEND_FOR_REPAIR.name: Dead.NEVER_LEGAL,
        RETURN_FROM_REPAIR.name: Dead.NEVER_FIT_BAND,
        ATTACH.name: Dead.NEVER_CHOSEN,
        # No binding of its roles ever existed to try.
        INSTALL_AND_ATTACH.name: Dead.NEVER_LEGAL,
    }


def test_step_groups_never_run_are_judged_over_the_whole_batch() -> None:
    report = catalogue(BATCH, PACK)

    # Only the groups of intents that started; each by its first step. The
    # decision is never legal in the first scenario, but passes in the
    # second, so it never fit.
    assert report.never_run == {
        (REPAIR_AND_RETURN.name, 1): Dead.NEVER_LEGAL,
        (REPAIR_OR_RETIRE.name, 1): Dead.NEVER_FIT_BAND,
        (INSTALL_AND_REFOCUS.name, 1): Dead.NEVER_REACHED,
    }


def test_refusals_are_summed_per_intent_and_reason() -> None:
    report = catalogue(BATCH, PACK)

    assert report.refusals == {
        (INSTALL.name, StepRefusal.DATE_INFEASIBLE): 4,
        (REPAIR_AND_RETURN.name, StepRefusal.DATE_INFEASIBLE): 1,
        (SEND_FOR_REPAIR.name, Refusal.GATE_FAILED): 3,
    }


def test_date_infeasible_refusals_are_counted_for_arc_starts_only() -> None:
    report = catalogue(BATCH, PACK)

    # The install is a one-session errand, so not an arc.
    assert report.date_infeasible_starts == {REPAIR_AND_RETURN.name: 1}


def test_dropped_due_steps_are_counted_per_intent_step_and_reason() -> None:
    report = catalogue(BATCH, PACK)

    # A group skipped for a role never made counts beside the drops.
    assert report.dropped == {
        (REPAIR_AND_RETURN.name, 1, Refusal.GATE_FAILED): 2,
        (REPAIR_OR_RETIRE.name, 1, SkipReason.ROLE_UNBOUND): 1,
    }


def test_arc_steps_that_ran_are_neither_dropped_nor_ended() -> None:
    key = ScenarioKey(1, num_sessions=2)
    report = GenerationReport(
        key=key,
        sessions=(),
        arc_steps=(
            ArcStepReport(REPAIR_AND_RETURN.name, 1, 1, ArcOutcome.CHOSEN, 1),
            ArcStepReport(REPAIR_AND_RETURN.name, 2, 1, ArcOutcome.FORCED, 3),
        ),
    )

    report_of_ran = catalogue([(key, Log(), report)], PACK)

    assert report_of_ran.dropped == {}
    assert report_of_ran.scenario_ended == {}


def test_arcs_the_scenario_ended_are_counted_per_intent_and_step() -> None:
    report = catalogue(BATCH, PACK)

    assert report.scenario_ended == {(REPAIR_AND_RETURN.name, 1): 1}


def test_one_of_steps_with_a_blocked_alternative_are_summed() -> None:
    report = catalogue(BATCH, PACK)

    assert report.blocked_one_ofs == {(REPAIR_OR_RETIRE.name, 1): 3}


def _repaired_and_returned(num_sessions: int) -> Log:
    """A log whose one telescope is repaired, then returned when due."""

    script = [
        INSTALL.name,
        None,
        First(REPAIR_AND_RETURN.name),
        None,
        Due(REPAIR_AND_RETURN.name),
    ]

    return generate_in_band(
        script, uncapped(SYNTHETIC_PACK), WIDE, num_sessions=num_sessions
    ).base_log


def _installed(num_sessions: int) -> Log:
    """A log with one telescope installed, and nothing else."""

    return generate_in_band(
        [INSTALL.name], uncapped(SYNTHETIC_PACK), WIDE, num_sessions
    ).base_log


def _scenario(num_sessions: int, seed: int, log: Log) -> Scenario:
    """A scenario of the batch with an empty report beside its log."""

    key = ScenarioKey(seed, num_sessions)
    return key, log, GenerationReport(key=key, sessions=())


def test_chain_lengths_are_read_per_level_type_and_relation() -> None:
    batch = [
        _scenario(3, 1, _repaired_and_returned(3)),
        _scenario(3, 2, _installed(3)),
        _scenario(1, 3, _installed(1)),
    ]

    chains = catalogue(batch, PACK).chain_lengths

    # Observing, repairing, observing again: three writes on one telescope.
    assert chains[(3, TELESCOPE, CONDITION)] == Spread(2, 1, 2.0, 3)
    assert chains[(3, TELESCOPE, MOUNT_CODE)] == Spread(2, 1, 1.0, 1)
    assert chains[(1, TELESCOPE, CONDITION)] == Spread(1, 1, 1.0, 1)
    assert {level for level, _, _ in chains} == {1, 3}


def test_an_empty_batch_gives_an_empty_report() -> None:
    assert catalogue([], PACK) == CatalogueReport(scenarios=0)


def test_an_empty_batch_renders_every_heading_and_nothing_under_them() -> None:
    text = render(catalogue([], PACK))

    assert text == "Catalogue report: 0 scenarios\n" + "".join(
        f"\n{heading}\n  (none)\n" for heading in HEADINGS
    )


# Written out whole, so a line under the wrong heading shows, and pinned,
# so drift across runs shows; it changes only if the report or batch does.
RENDERED = """\
Catalogue report: 3 scenarios

Backbone length per tier
  tier 0: 2 sessions, min 3, median 6, max 9, 50% in band
  tier 1: 2 sessions, min 1, median 4, max 7, 50% in band

Intents never started
  never legal: install_and_attach, send_for_repair
  never fit a band: return_from_repair
  offered, never chosen: attach_camera

Step groups never run
  never legal: repair_and_return step 1
  never fit a band: repair_or_retire step 1
  never reached: install_and_refocus step 1

Refusals per intent and reason
  install_telescope, date_infeasible: 4
  repair_and_return, date_infeasible: 1
  send_for_repair, gate_failed: 3

date_infeasible refusals of arc starts
  repair_and_return: 1

Due steps dropped per intent, step and reason
  repair_and_return step 1, gate_failed: 2
  repair_or_retire step 1, role_unbound: 1

one_of steps with an alternative blocked
  repair_or_retire step 1: 3

Sessions that ended short per tier
  tier 0: 0 of 2
  tier 1: 1 of 2

Arcs ended scenario_ended per intent and step
  repair_and_return step 1: 1

Chain lengths per num_sessions level, type and relation
  3 sessions, TELESCOPE.condition: 1 pairs, min 3, median 3, max 3
  3 sessions, TELESCOPE.finderLens: 1 pairs, min 1, median 1, max 1
  3 sessions, TELESCOPE.lensKind: 1 pairs, min 1, median 1, max 1
  3 sessions, TELESCOPE.magnification: 1 pairs, min 1, median 1, max 1
  3 sessions, TELESCOPE.mirrorSize: 1 pairs, min 1, median 1, max 1
  3 sessions, TELESCOPE.mountCode: 1 pairs, min 1, median 1, max 1

Injection recipes disabled per binding type or MUTATE
  (none)
"""


def test_the_rendering_holds_every_line_under_its_heading() -> None:
    batch = [*BATCH, _scenario(3, 1, _repaired_and_returned(3))]

    assert render(catalogue(batch, PACK)) == RENDERED


def test_the_recipes_the_pack_disables_are_listed_per_binding_type() -> None:
    # The one arc making a telescope and then a camera on it, the shape of a
    # telescope lure with a fresh camera, is left out.
    pack = load_disabling(
        unweighted(without_intent(INSTALL_AND_ATTACH.name)),
        TELESCOPE_WITH_FRESH_CAMERA,
    )

    # A fact of the pack's, so an empty batch lists it too.
    for batch in ([], [_scenario(3, 1, _repaired_and_returned(3))]):
        report = catalogue(batch, pack)
        assert report.disabled_recipes == (TELESCOPE_WITH_FRESH_CAMERA,)
        assert (
            "\nInjection recipes disabled per binding type or MUTATE\n"
            "  lure_fresh_holder: TELESCOPE mountedOn backward CAMERA\n"
        ) in render(report)


def test_the_mutates_the_pack_never_injects_are_listed() -> None:
    # The one refocus follows a camera mounted on the telescope.
    pack = REFOCUSED_AFTER_ATTACHING

    for batch in ([], [_scenario(3, 1, _repaired_and_returned(3))]):
        report = catalogue(batch, pack)
        assert report.disabled_recipes == ()
        assert report.disabled_mutates == (REFOCUS_TELESCOPE,)
        assert (
            "\nInjection recipes disabled per binding type or MUTATE\n"
            "  top_up, lure_update, agreeing_decoy: REFOCUS_TELESCOPE\n"
        ) in render(report)


def test_the_rendering_is_the_same_for_the_batch_in_any_order() -> None:
    forward = render(catalogue(BATCH, PACK))
    backward = render(catalogue(list(reversed(BATCH)), PACK))

    assert forward == backward
