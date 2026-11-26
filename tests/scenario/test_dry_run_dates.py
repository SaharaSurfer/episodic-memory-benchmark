from hypothesis import given, settings

from mbench.core.dates import feasible, log_constraints
from mbench.packs.declared import DROP, Intent, Pack
from mbench.packs.spec import LoadedPack, Then
from mbench.scenario.choosers import Uniform
from mbench.scenario.dry_runs import StepRefusal
from mbench.scenario.generate import generate
from mbench.scenario.key import ScenarioKey
from mbench.scenario.report import ArcOutcome, ArcStepReport
from tests.packs.base.behaviour import with_intents
from tests.packs.base.pack import BASE_PACK
from tests.scenario.fixtures import (
    CAMERAS_THREE_DAYS_BACK,
    INSTALL_THEN_DECIDE,
    REFOCUS_IN_TWO,
    REFOCUS_LATE,
    REFOCUS_SOON,
    RETURN_OR_RETIRE_AFTER_FOUR_DAYS,
    install_then_refocus,
)
from tests.scenario.scripted import (
    UNIFORM_CONFIG,
    UNIFORM_KEYS,
    WIDE,
    due_sessions,
    generate_in_band,
    uncapped,
)

# Its refocus may come in any of the next three sessions, four days on at
# the least: never inside a `REFOCUS_IN_TWO` started with it.
REFOCUS_AFTER_FOUR_DAYS = install_then_refocus(
    "refocus_after_four_days", (1, 3), DROP, (4, None)
)

# Its refocus may come in either of the next two sessions, four days on at
# the least: never inside a `REFOCUS_IN_TWO` started with it.
REFOCUS_SOON_AFTER_FOUR_DAYS = install_then_refocus(
    "refocus_soon_after_four_days", (1, 2), DROP, (4, None)
)


def _pack(*intents: Intent, base: Pack = BASE_PACK) -> LoadedPack:
    """The synthetic behaviour on `base` with these intents, uncapped."""

    return uncapped(with_intents(*intents, base=base))


def test_a_drop_step_dated_out_of_its_whole_window_is_dropped_for_dates() -> (
    None
):
    intent = REFOCUS_SOON_AFTER_FOUR_DAYS

    # Both start in session 1. The forced refocus reserved for session 3
    # holds sessions 2 and 3 within three days of session 1, the step's
    # whole window.
    generated = generate_in_band(
        [REFOCUS_IN_TWO.name, intent.name, None, None, None],
        _pack(REFOCUS_IN_TWO, intent),
        WIDE,
        3,
    )

    assert not due_sessions(generated, intent.name)
    assert generated.report.arc_steps == (
        ArcStepReport(
            REFOCUS_IN_TWO.name, 1, step=1, outcome=ArcOutcome.FORCED, gap=2
        ),
        ArcStepReport(
            intent.name,
            2,
            step=1,
            outcome=ArcOutcome.DROPPED,
            gap=2,
            reason=StepRefusal.DATE_INFEASIBLE,
        ),
    )


def _then(step: ArcStepReport) -> Then:
    """Whether the arc step was an obligation or an option."""

    window = UNIFORM_PACK.intents[step.intent].steps[step.step].window
    assert window is not None
    return window.then


UNIFORM_PACK = _pack(
    REFOCUS_LATE,
    REFOCUS_SOON,
    REFOCUS_IN_TWO,
    REFOCUS_AFTER_FOUR_DAYS,
    INSTALL_THEN_DECIDE,
    RETURN_OR_RETIRE_AFTER_FOUR_DAYS,
    base=CAMERAS_THREE_DAYS_BACK,
)


@given(key=UNIFORM_KEYS)
@settings(max_examples=30)
def test_under_uniform_no_forced_step_is_dropped_for_its_dates(
    key: ScenarioKey,
) -> None:
    base_log, _, report = generate(key, UNIFORM_PACK, UNIFORM_CONFIG, Uniform())

    # A `DROP` step its dates keep out to its window's end is dropped for
    # them; a forced one never is.
    assert not any(
        step.outcome is ArcOutcome.DROPPED
        and step.reason == StepRefusal.DATE_INFEASIBLE
        and _then(step) is Then.FORCE
        for step in report.arc_steps
    )
    assert feasible(
        len(base_log.sessions), log_constraints(base_log, UNIFORM_PACK)
    )
