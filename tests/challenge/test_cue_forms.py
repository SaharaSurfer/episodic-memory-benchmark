import datetime
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import replace
from functools import cache
from random import Random

import pytest

from mbench.challenge import construction
from mbench.challenge.construction import Anchor, Challenge
from mbench.challenge.cue import (
    EVENT_FORMS,
    CueEvent,
    CueForm,
    DatedCue,
    date_forms,
    drawn_cue,
)
from mbench.challenge.draw import DatedPosition
from mbench.challenge.spec import Mode
from mbench.config import BenchmarkConfig, CueWeights
from mbench.core.folds.graph import Graph
from mbench.core.records.ids import NodeId
from mbench.core.records.log import Log, SessionRow
from tests.challenge.building import CONFIG, FOUR_VERSIONS, built
from tests.challenge.writer import FOCAL_LENGTH_PACK, focal_length_backbone
from tests.packs.base.pack import MOUNT_CODE, TELESCOPE
from tests.packs.base.values import MountCode

# Draws a share is read over.
DRAWS = 3000
# Task seeds a rule every built cue keeps is checked over.
SEEDS = 30
# Task seeds a share of built cues is read over, a third or so a position.
SHARE_SEEDS = 120

DATED_FOUR = replace(FOUR_VERSIONS, mode=Mode.DATED)

JAN_3 = datetime.date(2022, 1, 3)
JAN_20 = datetime.date(2022, 1, 20)
FEB_9 = datetime.date(2022, 2, 9)
JAN_2023 = datetime.date(2023, 1, 9)


def _dated(*dates: datetime.date) -> Log:
    """A log of sessions alone, session n on the nth date."""

    return Log(
        sessions={
            index: SessionRow(index, date=date)
            for index, date in enumerate(dates, start=1)
        }
    )


def test_a_session_alone_in_its_month_has_a_coarse_and_an_exact_form() -> None:
    log = _dated(JAN_3, JAN_20, FEB_9)

    assert date_forms(log, 3) == (
        DatedCue(CueForm.COARSE, FEB_9),
        DatedCue(CueForm.EXACT, FEB_9),
    )


def test_two_sessions_in_one_month_give_neither_a_coarse_form() -> None:
    log = _dated(JAN_3, JAN_20, FEB_9)

    assert date_forms(log, 1) == (DatedCue(CueForm.EXACT, JAN_3),)
    assert date_forms(log, 2) == (DatedCue(CueForm.EXACT, JAN_20),)


def test_two_sessions_on_one_date_give_neither_any_form() -> None:
    log = _dated(JAN_3, FEB_9, FEB_9)

    assert date_forms(log, 2) == ()
    assert date_forms(log, 3) == ()


def test_the_same_month_of_another_year_is_another_coarse_period() -> None:
    log = _dated(JAN_3, FEB_9, JAN_2023)

    assert [cue.form for cue in date_forms(log, 1)] == [
        CueForm.COARSE,
        CueForm.EXACT,
    ]


def test_an_undated_session_has_no_form_to_name_it_by() -> None:
    log = Log(sessions={1: SessionRow(1, date=JAN_3), 2: SessionRow(2)})

    with pytest.raises(ValueError, match="session 2 of the log is not dated"):
        date_forms(log, 2)


# A date form's words name no entity, so whoever "it" is reads alike.
NO_ONE = NodeId("no-one")


def test_a_coarse_cue_names_every_session_of_its_month_and_no_other() -> None:
    cue = DatedCue(CueForm.COARSE, JAN_3)
    log = _dated(JAN_3, JAN_20, FEB_9, JAN_2023)

    assert cue.names(log, Graph(), NO_ONE) == {1, 2}


def test_an_exact_cue_names_the_sessions_of_its_date_alone() -> None:
    cue = DatedCue(CueForm.EXACT, JAN_3)
    log = _dated(JAN_3, JAN_20, JAN_3)

    assert cue.names(log, Graph(), NO_ONE) == {1, 3}


BOTH = (DatedCue(CueForm.COARSE, FEB_9), DatedCue(CueForm.EXACT, FEB_9))


def _weights(
    coarse: float = 2,
    exact: float = 1,
    exact_share: float = 0,
    event: float = 0,
) -> CueWeights:
    """Cue weights, the event forms weighing nothing unless given a weight."""

    return CueWeights(
        event=event, coarse=coarse, exact=exact, exact_share=exact_share
    )


def _drawn_forms(
    cues: tuple[DatedCue, ...], weights: CueWeights
) -> Counter[CueForm]:
    """How often each form is drawn over the draws, a stream per draw."""

    drawn = Counter[CueForm]()
    for seed in range(DRAWS):
        cue = drawn_cue(cues, weights, Random(seed))
        assert cue is not None
        drawn[cue.form] += 1

    return drawn


def test_weights_giving_exact_its_share_hold_with_an_exact_share() -> None:
    drawn = _drawn_forms(BOTH, _weights(coarse=2, exact=1, exact_share=0.2))

    assert drawn[CueForm.COARSE] / DRAWS == pytest.approx(2 / 3, abs=0.03)


@pytest.mark.parametrize(
    ("coarse", "exact", "share"),
    [(9, 1, 0.4), (1, 0, 0.2)],
    ids=["exact_weight_short", "exact_weight_nothing"],
)
def test_an_exact_weight_short_of_the_share_is_raised_to_it(
    coarse: float, exact: float, share: float
) -> None:
    drawn = _drawn_forms(BOTH, _weights(coarse, exact, share))

    assert drawn[CueForm.EXACT] / DRAWS == pytest.approx(share, abs=0.03)


def test_the_one_form_available_is_drawn_though_it_weighs_nothing() -> None:
    exact = DatedCue(CueForm.EXACT, FEB_9)

    drawn = _drawn_forms((exact,), _weights(coarse=1, exact=0))

    assert drawn == {CueForm.EXACT: DRAWS}


def test_forms_that_all_weigh_nothing_are_drawn_alike() -> None:
    drawn = _drawn_forms(BOTH, _weights(coarse=0, exact=0))

    assert drawn[CueForm.COARSE] / DRAWS == pytest.approx(1 / 2, abs=0.03)


def test_no_cue_is_drawn_when_no_form_names_the_session() -> None:
    assert drawn_cue((), _weights(exact_share=1), Random(0)) is None


THREE_TO_ONE = _weights(event=3, coarse=2, exact=1)


def _event(form: CueForm, entity: str) -> DatedCue:
    """An event cue of the form on the entity's INIT, an own one's unnamed."""

    if form is CueForm.EVENT_OWN:
        return DatedCue(form, FEB_9, CueEvent())

    return DatedCue(
        form,
        FEB_9,
        CueEvent(Anchor(TELESCOPE, {MOUNT_CODE: MountCode(entity)})),
    )


def test_the_three_kinds_are_drawn_in_their_weights() -> None:
    cues = (_event(CueForm.EVENT_OWN, "asked"), *BOTH)

    drawn = _drawn_forms(cues, THREE_TO_ONE)

    assert drawn[CueForm.EVENT_OWN] / DRAWS == pytest.approx(1 / 2, abs=0.03)
    assert drawn[CueForm.COARSE] / DRAWS == pytest.approx(1 / 3, abs=0.03)
    assert drawn[CueForm.EXACT] / DRAWS == pytest.approx(1 / 6, abs=0.03)


def test_many_events_weigh_as_one_and_are_drawn_alike() -> None:
    cues = (
        _event(CueForm.EVENT_OWN, "asked"),
        _event(CueForm.EVENT_OTHER, "a"),
        _event(CueForm.EVENT_OTHER, "b"),
        *BOTH,
    )

    drawn = _drawn_forms(cues, THREE_TO_ONE)

    events = drawn[CueForm.EVENT_OWN] + drawn[CueForm.EVENT_OTHER]
    assert events / DRAWS == pytest.approx(1 / 2, abs=0.03)
    assert drawn[CueForm.EVENT_OWN] / events == pytest.approx(1 / 3, abs=0.04)


def _with_weights(weights: CueWeights) -> BenchmarkConfig:
    """The test config with these cue weights."""

    return replace(
        CONFIG, challenge=replace(CONFIG.challenge, cue_weights=weights)
    )


def _a_month_apart(log: Log) -> Log:
    """The log with each session 31 days after the one before."""

    # No month is longer, so no two sessions share one, however many.
    start = datetime.date(2022, 1, 1)

    return replace(
        log,
        sessions={
            index: replace(row, date=start + datetime.timedelta(31 * index))
            for index, row in log.sessions.items()
        },
    )


def _middle_versions_in_one_month(log: Log) -> Log:
    """As a month apart, but session 3 the day after session 2."""

    apart = _a_month_apart(log)
    second = apart.sessions[2].date
    assert second is not None
    third = replace(apart.sessions[3], date=second + datetime.timedelta(1))

    return replace(apart, sessions={**apart.sessions, 3: third})


@cache
def _built_over_seeds(
    dating: Callable[[Log], Log], weights: CueWeights, seeds: int
) -> tuple[Challenge, ...]:
    """The refitted telescope's four focal lengths asked dated, per seed."""

    # Sessions 1 to 4 hold the four versions, so the dating decides which
    # of them a month alone names.
    base, _ = focal_length_backbone(700, 800, 900)
    # Read off the namespace: construction uses its dating, not exports it.
    real: Callable[..., Log] = vars(construction)["dated"]

    # Construction's own dating puts sessions days apart, so most share a
    # month with another, and hardly any has a coarse form.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(construction, "dated", lambda *args: dating(real(*args)))
        return tuple(
            built(
                base,
                DATED_FOUR,
                config=_with_weights(weights),
                pack=FOCAL_LENGTH_PACK,
                task_seed=seed,
            )
            for seed in range(seeds)
        )


def _asked_in(challenge: Challenge) -> int:
    """The session of the version asked: its one evidence session."""

    # The backbone re-says no focal length, so it is said once.
    (session,) = challenge.evaluation_key.evidence

    return session


def _alone_in_its_month(log: Log, session: int) -> bool:
    """Whether no other session of the log falls in the session's month."""

    def month(index: int) -> tuple[int, int]:
        date = log.sessions[index].date
        assert date is not None
        return date.year, date.month

    return [
        index for index in log.sessions if month(index) == month(session)
    ] == [session]


def test_a_built_cue_is_coarse_just_where_its_month_names_one_session() -> None:
    challenges = _built_over_seeds(
        _middle_versions_in_one_month, _weights(coarse=1, exact=0), SEEDS
    )

    offered = set()
    for challenge in challenges:
        report = challenge.report
        cue = challenge.target_spec.cue
        session = _asked_in(challenge)
        assert cue is not None

        # Counted here by month, apart from the cue's own `names`.
        expected = (
            (CueForm.COARSE, CueForm.EXACT)
            if _alone_in_its_month(challenge.merged_log, session)
            else (CueForm.EXACT,)
        )
        dates = tuple(
            form for form in report.cue_forms if form not in EVENT_FORMS
        )
        assert dates == expected
        # The exact form and the events weigh nothing, so a coarse form is
        # drawn wherever one is offered; elsewhere they are drawn alike.
        assert report.cue_form is cue.form
        if CueForm.COARSE in dates:
            assert cue.form is CueForm.COARSE
        else:
            assert cue.form in {CueForm.EXACT, *EVENT_FORMS}
        assert cue.date == challenge.merged_log.sessions[session].date
        offered.add(dates)

    # Both a session alone in its month and one sharing it were asked.
    assert offered == {(CueForm.COARSE, CueForm.EXACT), (CueForm.EXACT,)}


def test_a_full_exact_share_makes_every_cue_exact() -> None:
    challenges = _built_over_seeds(
        _a_month_apart, _weights(coarse=1, exact=0, exact_share=1), SEEDS
    )

    assert {challenge.report.cue_form for challenge in challenges} == {
        CueForm.EXACT
    }


def _exact_share_by_position(
    challenges: tuple[Challenge, ...],
) -> dict[DatedPosition, float]:
    """Per dated position, the share of its cues that are exact."""

    forms: defaultdict[DatedPosition, list[CueForm]] = defaultdict(list)
    for challenge in challenges:
        report = challenge.report
        assert report.dated_position is not None
        assert report.cue_form is not None
        forms[report.dated_position].append(report.cue_form)

    return {
        position: drawn.count(CueForm.EXACT) / len(drawn)
        for position, drawn in forms.items()
    }


def test_every_dated_position_draws_about_the_exact_share() -> None:
    # A month apart, every session has both forms, and the exact form
    # weighs nothing, so only the share draws it.
    challenges = _built_over_seeds(
        _a_month_apart,
        _weights(coarse=1, exact=0, exact_share=0.5),
        SHARE_SEEDS,
    )

    shares = _exact_share_by_position(challenges)

    # The share is a chance each draw keeps, checked on the draw itself
    # above; here, that no position strays from it. With a third or so of
    # the seeds a position, the share read may fall short of the chance.
    assert set(shares) == set(DatedPosition)
    for share in shares.values():
        assert share == pytest.approx(0.5, abs=0.15)


def _kind(form: CueForm) -> str:
    """The form, the event forms counted as one kind."""

    return "event" if form in EVENT_FORMS else form


def test_built_cues_are_drawn_in_the_weights_of_the_kinds_offered() -> None:
    weights = _weights(event=3, coarse=2, exact=1)
    weight = {"event": 3.0, CueForm.COARSE: 2.0, CueForm.EXACT: 1.0}
    challenges = _built_over_seeds(_a_month_apart, weights, SHARE_SEEDS)

    # Each challenge's chance of a kind is its weight among the kinds it
    # offers; summed, the count each kind should be drawn.
    expected = defaultdict[str, float](float)
    drawn = Counter[str]()
    for challenge in challenges:
        report = challenge.report
        assert report.cue_form is not None
        offered = {_kind(form) for form in report.cue_forms}
        total = sum(weight[kind] for kind in offered)
        for kind in offered:
            expected[kind] += weight[kind] / total
        drawn[_kind(report.cue_form)] += 1

    # Some sessions hold an event and some don't, so the kinds offered vary;
    # drawn alike instead, the exact date would come half as often again.
    assert {"event", CueForm.COARSE, CueForm.EXACT} <= set(drawn)
    for kind, count in expected.items():
        assert drawn[kind] / SHARE_SEEDS == pytest.approx(
            count / SHARE_SEEDS, abs=0.08
        )
