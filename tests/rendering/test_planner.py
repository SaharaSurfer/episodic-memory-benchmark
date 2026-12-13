from dataclasses import replace

import pytest

from mbench.packs.spec import Draw, LoadedPack, SourceKind
from mbench.rendering.broker_view import (
    DisclosureView,
    EntityView,
    Frame,
    SessionView,
    broker_view,
)
from mbench.rendering.planner import (
    Plan,
    PlannedTurn,
    TurnKind,
    check_plan,
    plan_session,
)
from mbench.startup import Benchmark
from mbench.task_builder import Task
from tests.rendering.built_tasks import PLACES

ACCOUNT = EntityView(
    handle="E1",
    type="DEPOSIT_ACCOUNT",
    mention="the savings account ending 4471",
    anchor_parts=("savings", "ending 4471"),
)
CARD = EntityView(
    handle="E2",
    type="CARD",
    mention="the debit card ending 8203",
    anchor_parts=("debit", "ending 8203"),
)
OPENING = Frame(
    action_type="OPEN_DEPOSIT_ACCOUNT",
    verb="opened {referent}",
    initiator="CLIENT",
    source="customer",
    source_kind=SourceKind.SPEAKER,
)
LETTER = Frame(
    action_type="CHANGE_ACCOUNT_FEE",
    verb="changed the monthly fee on {referent}",
    initiator="BANK",
    source="letter",
    source_kind=SourceKind.DOCUMENT,
)


@pytest.fixture
def quiet(benchmark: Benchmark) -> LoadedPack:
    """The finance pack with no speaker that asks: alternation inserts acks."""

    return _asking(benchmark.pack, False)


def test_a_unit_holds_at_most_disclosures_per_turn(
    quiet: LoadedPack,
) -> None:
    session = _session(*[(ACCOUNT, OPENING)] * 4)

    assert _body(plan_session(session, quiet, 3)) == (
        PlannedTurn("customer", TurnKind.STATE, _of(session, "d1", "d2", "d3")),
        PlannedTurn(
            "customer",
            TurnKind.STATE,
            _of(session, "d4"),
            brief="the savings account ending 4471",
        ),
    )


@pytest.mark.parametrize(
    ("entity", "frame"),
    [
        pytest.param(CARD, OPENING, id="entity"),
        pytest.param(
            ACCOUNT,
            replace(OPENING, action_type="CHANGE_ACCOUNT_FEE"),
            id="action type",
        ),
        pytest.param(
            ACCOUNT, replace(OPENING, initiator="BANK"), id="initiator"
        ),
        pytest.param(
            ACCOUNT,
            replace(OPENING, source="email", source_kind=SourceKind.DOCUMENT),
            id="source",
        ),
    ],
)
def test_a_change_of_frame_or_entity_starts_a_unit(
    entity: EntityView, frame: Frame, quiet: LoadedPack
) -> None:
    session = _session((ACCOUNT, OPENING), (entity, frame))

    assert [
        turn.disclosures
        for turn in plan_session(session, quiet, 3).turns
        if turn.kind is TurnKind.STATE
    ] == [
        _of(session, "d1"),
        _of(session, "d2"),
    ]


def test_a_speaker_states_its_own_and_a_document_falls_to_its_initiator(
    quiet: LoadedPack,
) -> None:
    session = _session(
        (ACCOUNT, OPENING),
        (ACCOUNT, replace(OPENING, source="operator")),
        (ACCOUNT, LETTER),
        (ACCOUNT, replace(LETTER, initiator="CLIENT")),
    )

    assert _body(plan_session(session, quiet, 3)) == (
        PlannedTurn("customer", TurnKind.STATE, _of(session, "d1")),
        PlannedTurn(
            "operator",
            TurnKind.STATE,
            _of(session, "d2"),
            brief="the savings account ending 4471",
        ),
        PlannedTurn(
            "operator",
            TurnKind.STATE,
            _of(session, "d3"),
            brief="the savings account ending 4471",
        ),
        PlannedTurn(
            "customer",
            TurnKind.STATE,
            _of(session, "d4"),
            brief="the savings account ending 4471",
        ),
    )


def test_a_document_whose_initiator_has_no_speaker_raises(
    benchmark: Benchmark,
) -> None:
    session = _session((ACCOUNT, replace(LETTER, initiator="REGULATOR")))

    with pytest.raises(ValueError, match="REGULATOR"):
        plan_session(session, benchmark.pack, 3)


def test_riders_join_their_entity_s_first_unit_outside_the_count(
    quiet: LoadedPack,
) -> None:
    session = _session(*[(ACCOUNT, OPENING)] * 5, riders=("d2", "d4"))

    assert _body(plan_session(session, quiet, 3)) == (
        PlannedTurn(
            "customer",
            TurnKind.STATE,
            _of(session, "d2", "d4", "d1", "d3", "d5"),
        ),
    )


def test_a_rider_is_held_back_for_the_first_unit_only(
    quiet: LoadedPack,
) -> None:
    session = _session(*[(ACCOUNT, OPENING)] * 5, riders=("d5",))

    assert _body(plan_session(session, quiet, 3)) == (
        PlannedTurn(
            "customer",
            TurnKind.STATE,
            _of(session, "d5", "d1", "d2", "d3"),
        ),
        PlannedTurn(
            "customer",
            TurnKind.STATE,
            _of(session, "d4"),
            brief="the savings account ending 4471",
        ),
    )


def test_riders_with_nothing_else_to_ride_are_one_unit_at_the_first_rider(
    quiet: LoadedPack,
) -> None:
    session = _session(
        (ACCOUNT, OPENING),
        (CARD, OPENING),
        (CARD, OPENING),
        (ACCOUNT, OPENING),
        (CARD, OPENING),
        riders=("d2", "d3", "d5"),
    )

    assert _body(plan_session(session, quiet, 2)) == (
        PlannedTurn("customer", TurnKind.STATE, _of(session, "d1")),
        PlannedTurn(
            "customer",
            TurnKind.STATE,
            _of(session, "d2", "d3", "d5"),
        ),
        PlannedTurn("customer", TurnKind.STATE, _of(session, "d4")),
    )


def test_a_conflict_is_one_state_turn_then_notice_and_unresolved(
    quiet: LoadedPack,
) -> None:
    session = _session(
        (ACCOUNT, LETTER),
        (ACCOUNT, LETTER),
        (ACCOUNT, LETTER),
        fees={"d1": "$5.00", "d3": "$7.00"},
    )
    about = "the monthly fee on the savings account ending 4471"

    assert _body(plan_session(session, quiet, 3)) == (
        PlannedTurn("operator", TurnKind.STATE, _of(session, "d1", "d3")),
        PlannedTurn("customer", TurnKind.NOTICE, about=about),
        PlannedTurn("operator", TurnKind.UNRESOLVED, about=about),
        PlannedTurn("operator", TurnKind.STATE, _of(session, "d2")),
    )


def test_an_agreeing_pair_is_one_turn_by_its_first_speaker_source(
    quiet: LoadedPack,
) -> None:
    session = _session(
        (ACCOUNT, LETTER),
        (ACCOUNT, replace(OPENING, action_type="CHANGE_ACCOUNT_FEE")),
        fees={"d1": "$5.00", "d2": "$5.00"},
    )

    assert _body(plan_session(session, quiet, 3)) == (
        PlannedTurn("operator", TurnKind.RAISE, _of(session, "d1", "d2")),
        PlannedTurn(
            "customer",
            TurnKind.STATE,
            _of(session, "d1", "d2"),
            brief="the savings account ending 4471",
        ),
    )


def test_a_pair_joins_no_unit_and_none_joins_it(
    quiet: LoadedPack,
) -> None:
    session = _session(
        *[(ACCOUNT, OPENING)] * 4, fees={"d2": "$5.00", "d3": "$5.00"}
    )

    assert [
        turn.disclosures for turn in _body(plan_session(session, quiet, 3))
    ] == [
        _of(session, "d1"),
        _of(session, "d2", "d3"),
        _of(session, "d4"),
    ]


def test_a_pair_takes_its_entity_s_riders_when_it_is_the_first_unit(
    quiet: LoadedPack,
) -> None:
    session = _session(
        *[(ACCOUNT, OPENING)] * 3,
        riders=("d1",),
        fees={"d2": "$5.00", "d3": "$5.00"},
    )

    assert _body(plan_session(session, quiet, 3)) == (
        PlannedTurn("customer", TurnKind.STATE, _of(session, "d1", "d2", "d3")),
    )


def test_a_write_and_a_later_read_of_one_pair_are_not_a_pair(
    quiet: LoadedPack,
) -> None:
    read = Frame(
        action_type="READ",
        verb=None,
        initiator="CLIENT",
        source="operator",
        source_kind=SourceKind.SPEAKER,
    )
    session = _session(
        (ACCOUNT, LETTER),
        (ACCOUNT, read),
        fees={"d1": "$5.00", "d2": "$7.00"},
    )

    assert _body(plan_session(session, quiet, 3)) == (
        PlannedTurn("operator", TurnKind.STATE, _of(session, "d1")),
        PlannedTurn(
            "customer",
            TurnKind.RAISE,
            _of(session, "d2"),
            brief="the savings account ending 4471",
        ),
        PlannedTurn(
            "operator",
            TurnKind.STATE,
            _of(session, "d2"),
            brief="the savings account ending 4471",
        ),
    )


def test_a_raise_by_the_initiator_s_speaker_carries_the_unit_s_riders(
    benchmark: Benchmark,
) -> None:
    session = _session(
        *[(ACCOUNT, replace(OPENING, source="operator"))] * 2, riders=("d1",)
    )

    assert _body(plan_session(session, benchmark.pack, 3)) == (
        PlannedTurn("customer", TurnKind.RAISE, _of(session, "d1", "d2")),
        PlannedTurn("operator", TurnKind.STATE, _of(session, "d1", "d2")),
    )


def test_a_raise_is_once_per_run_of_one_entity_and_initiator(
    quiet: LoadedPack,
) -> None:
    told = replace(OPENING, source="operator")
    session = _session((ACCOUNT, told), (ACCOUNT, told), (CARD, told))

    assert _body(plan_session(session, quiet, 1)) == (
        PlannedTurn("customer", TurnKind.RAISE, _of(session, "d1")),
        PlannedTurn(
            "operator",
            TurnKind.STATE,
            _of(session, "d1"),
            brief="the savings account ending 4471",
        ),
        PlannedTurn(
            "operator",
            TurnKind.STATE,
            _of(session, "d2"),
            brief="the savings account ending 4471",
        ),
        PlannedTurn("customer", TurnKind.RAISE, _of(session, "d3")),
        PlannedTurn(
            "operator",
            TurnKind.STATE,
            _of(session, "d3"),
            brief="the debit card ending 8203",
        ),
    )


def test_a_finance_session_opens_with_the_operator_s_intro_alone(
    benchmark: Benchmark,
) -> None:
    plan = plan_session(_session((ACCOUNT, OPENING)), benchmark.pack, 3)

    assert plan.turns[0] == PlannedTurn("operator", TurnKind.INTRO)
    assert [turn for turn in plan.turns if turn.kind is TurnKind.INTRO] == [
        PlannedTurn("operator", TurnKind.INTRO)
    ]


def test_intros_follow_the_pack_s_speaker_order(benchmark: Benchmark) -> None:
    pack = _drawn(benchmark.pack, Draw.PER_SESSION)

    plan = plan_session(_session((ACCOUNT, OPENING)), pack, 3)

    assert plan.turns[:2] == (
        PlannedTurn("customer", TurnKind.INTRO),
        PlannedTurn("operator", TurnKind.INTRO),
    )


def test_a_pack_with_no_speaker_drawn_per_session_has_no_intro(
    benchmark: Benchmark,
) -> None:
    pack = _drawn(benchmark.pack, Draw.PER_SCENARIO)

    plan = plan_session(_session((ACCOUNT, OPENING)), pack, 3)

    assert all(turn.kind is not TurnKind.INTRO for turn in plan.turns)


def test_the_starter_says_done_and_the_other_says_bye(
    benchmark: Benchmark,
) -> None:
    pack = replace(benchmark.pack, started_by="operator")

    plan = plan_session(_session((ACCOUNT, OPENING)), pack, 3)

    # The customer states the one unit, so the operator's first turn after
    # its intro is its done, which says why too.
    assert plan.turns[-2:] == (
        PlannedTurn("operator", TurnKind.DONE, purpose_first=True),
        PlannedTurn("customer", TurnKind.BYE),
    )


def test_a_pack_that_names_no_starter_raises(benchmark: Benchmark) -> None:
    pack = replace(benchmark.pack, started_by=None)

    with pytest.raises(ValueError, match="started"):
        plan_session(_session((ACCOUNT, OPENING)), pack, 3)


def test_a_speaker_that_asks_raises_between_two_state_turns_of_the_other(
    benchmark: Benchmark,
) -> None:
    session = _session(
        (ACCOUNT, LETTER),
        (ACCOUNT, replace(LETTER, action_type="CLOSE_DEPOSIT_ACCOUNT")),
    )

    assert plan_session(session, benchmark.pack, 3).turns == (
        PlannedTurn("operator", TurnKind.INTRO),
        PlannedTurn(
            "customer", TurnKind.RAISE, _of(session, "d1"), purpose_first=True
        ),
        PlannedTurn(
            "operator",
            TurnKind.STATE,
            _of(session, "d1"),
            brief="the savings account ending 4471",
        ),
        PlannedTurn(
            "customer",
            TurnKind.RAISE,
            _of(session, "d2"),
            brief="the savings account ending 4471",
        ),
        PlannedTurn(
            "operator",
            TurnKind.STATE,
            _of(session, "d2"),
            brief="the savings account ending 4471",
        ),
        PlannedTurn("customer", TurnKind.DONE),
        PlannedTurn("operator", TurnKind.BYE),
    )


def test_a_speaker_that_doesn_t_ask_acknowledges_between_two_of_the_other(
    benchmark: Benchmark,
) -> None:
    session = _session(
        (ACCOUNT, OPENING),
        (ACCOUNT, replace(OPENING, action_type="CLOSE_DEPOSIT_ACCOUNT")),
    )

    assert plan_session(session, benchmark.pack, 3).turns == (
        PlannedTurn("operator", TurnKind.INTRO),
        PlannedTurn(
            "customer",
            TurnKind.STATE,
            _of(session, "d1"),
            lead=True,
            purpose_first=True,
        ),
        PlannedTurn("operator", TurnKind.ACK),
        PlannedTurn(
            "customer",
            TurnKind.STATE,
            _of(session, "d2"),
            brief="the savings account ending 4471",
        ),
        PlannedTurn("operator", TurnKind.ACK),
        PlannedTurn("customer", TurnKind.DONE),
        PlannedTurn("operator", TurnKind.BYE),
    )


@pytest.mark.parametrize(
    ("frame", "stater", "listener"),
    [
        pytest.param(LETTER, "operator", "customer", id="customer listens"),
        pytest.param(OPENING, "customer", "operator", id="operator listens"),
    ],
)
def test_a_state_turn_with_a_rider_is_acknowledged_never_raised(
    frame: Frame, stater: str, listener: str, benchmark: Benchmark
) -> None:
    pack = _asking(benchmark.pack, True)
    session = _session((CARD, frame), (ACCOUNT, frame), riders=("d2",))

    plan = plan_session(session, pack, 3)

    rider = plan.turns.index(
        PlannedTurn(stater, TurnKind.STATE, _of(session, "d2"), lead=True)
    )
    assert plan.turns[rider - 1] == PlannedTurn(listener, TurnKind.ACK)


def test_the_customer_s_ack_after_the_operator_opens_says_why(
    quiet: LoadedPack,
) -> None:
    session = _session((ACCOUNT, LETTER))

    assert plan_session(session, quiet, 3).turns == (
        PlannedTurn("operator", TurnKind.INTRO),
        PlannedTurn("customer", TurnKind.PURPOSE),
        PlannedTurn("operator", TurnKind.STATE, _of(session, "d1"), lead=True),
        PlannedTurn("customer", TurnKind.DONE),
        PlannedTurn("operator", TurnKind.BYE),
    )


def test_the_customer_s_first_state_begins_by_saying_why(
    benchmark: Benchmark,
) -> None:
    session = _session((ACCOUNT, OPENING))

    plan = plan_session(session, benchmark.pack, 3)

    assert plan.turns[1] == PlannedTurn(
        "customer",
        TurnKind.STATE,
        _of(session, "d1"),
        lead=True,
        purpose_first=True,
    )
    assert [turn for turn in plan.turns if turn.purpose_first] == [
        plan.turns[1]
    ]


@pytest.mark.parametrize(
    ("said", "asking", "lead"),
    [
        pytest.param(
            ((ACCOUNT, OPENING), (CARD, OPENING)),
            False,
            True,
            id="new entity after an ack",
        ),
        pytest.param(
            ((ACCOUNT, LETTER), (CARD, LETTER)),
            True,
            False,
            id="new entity after a raise",
        ),
        pytest.param(
            (
                (ACCOUNT, OPENING),
                (
                    ACCOUNT,
                    replace(OPENING, action_type="CLOSE_DEPOSIT_ACCOUNT"),
                ),
            ),
            False,
            False,
            id="same entity",
        ),
    ],
)
def test_a_state_about_an_entity_nobody_brought_up_is_marked_lead(
    said: tuple[tuple[EntityView, Frame], ...],
    asking: bool,
    lead: bool,
    benchmark: Benchmark,
) -> None:
    pack = _asking(benchmark.pack, asking)

    session = _session(*said)

    plan = plan_session(session, pack, 3)

    second = next(
        index
        for index, turn in enumerate(plan.turns)
        if turn.kind is TurnKind.STATE
        and turn.disclosures == _of(session, "d2")
    )
    assert plan.turns[second - 1].kind is (
        TurnKind.RAISE if asking else TurnKind.ACK
    )
    assert plan.turns[second].lead is lead


@pytest.mark.parametrize("name", list(PLACES))
def test_every_session_of_a_built_task_plans_without_raising(
    name: str, built: dict[str, Task], benchmark: Benchmark
) -> None:
    count = benchmark.config.broker.disclosures_per_turn

    for session in broker_view(
        built[name].challenge.merged_log, benchmark.pack
    ):
        plan_session(session, benchmark.pack, count)


@pytest.mark.parametrize("name", list(PLACES))
def test_the_same_view_pack_and_count_give_an_equal_plan(
    name: str, built: dict[str, Task], benchmark: Benchmark
) -> None:
    count = benchmark.config.broker.disclosures_per_turn

    for session in broker_view(
        built[name].challenge.merged_log, benchmark.pack
    ):
        assert plan_session(session, benchmark.pack, count) == plan_session(
            session, benchmark.pack, count
        )


@pytest.mark.parametrize("name", list(PLACES))
def test_every_finance_plan_ends_done_by_the_customer_then_bye(
    name: str, built: dict[str, Task], benchmark: Benchmark
) -> None:
    count = benchmark.config.broker.disclosures_per_turn

    for session in broker_view(
        built[name].challenge.merged_log, benchmark.pack
    ):
        plan = plan_session(session, benchmark.pack, count)

        assert plan.turns[-2:] == (
            PlannedTurn("customer", TurnKind.DONE),
            PlannedTurn("operator", TurnKind.BYE),
        )


_INTRO = PlannedTurn("operator", TurnKind.INTRO)
_ACK = PlannedTurn("operator", TurnKind.ACK)
_DONE = PlannedTurn("customer", TurnKind.DONE)
_BYE = PlannedTurn("operator", TurnKind.BYE)

# A body turn of a tampered plan: its speaker, kind and labels.
_Tampered = tuple[str, TurnKind, tuple[str, ...]]


@pytest.mark.parametrize(
    ("body", "fault"),
    [
        pytest.param(
            (
                ("customer", TurnKind.STATE, ("d1",)),
                ("operator", TurnKind.ACK, ()),
            ),
            "the plan of S-01 is wrong: d2 is in no state turn",
            id="a label dropped",
        ),
        pytest.param(
            (
                ("customer", TurnKind.STATE, ("d1", "d2")),
                ("operator", TurnKind.STATE, ("d2",)),
                ("customer", TurnKind.ACK, ()),
                ("operator", TurnKind.ACK, ()),
            ),
            "the plan of S-01 is wrong: d2 is in 2 state turns",
            id="a label stated twice",
        ),
        pytest.param(
            (
                ("customer", TurnKind.STATE, ("d1", "d2", "d9")),
                ("operator", TurnKind.ACK, ()),
            ),
            "the plan of S-01 is wrong: d9 is stated but isn't the session's",
            id="a label not the session's",
        ),
        pytest.param(
            (
                ("customer", TurnKind.STATE, ("d1",)),
                ("customer", TurnKind.STATE, ("d2",)),
                ("operator", TurnKind.ACK, ()),
            ),
            "the plan of S-01 is wrong: customer has turns 1 and 2 in a row",
            id="one speaker twice in a row",
        ),
    ],
)
def test_a_tampered_plan_fails_the_check_naming_the_fault(
    body: tuple[_Tampered, ...], fault: str
) -> None:
    session = _session((ACCOUNT, OPENING), (ACCOUNT, OPENING))
    # Its d1 and d2 are the session's, and its d9 is of no turn of it.
    wider = _session(*[(ACCOUNT, OPENING)] * 9)
    turns = tuple(
        PlannedTurn(speaker, kind, _of(wider, *labels))
        for speaker, kind, labels in body
    )

    with pytest.raises(AssertionError, match=fault):
        check_plan(Plan(session, (_INTRO, *turns, _DONE, _BYE)))


def test_a_plan_that_doesn_t_end_done_then_bye_fails_the_check() -> None:
    session = _session((ACCOUNT, OPENING))
    turns = (
        _INTRO,
        PlannedTurn("customer", TurnKind.STATE, _of(session, "d1")),
        _ACK,
        _DONE,
    )

    with pytest.raises(
        AssertionError,
        match="the plan of S-01 is wrong: it ends ack, done, not done, bye",
    ):
        check_plan(Plan(session, turns))


# The kinds of turn outside a plan's body: those that open and close every
# plan, and the ack that alternation inserts when the listener doesn't ask,
# which may have become the starter's purpose.
_OUTSIDE_BODY = {
    TurnKind.INTRO,
    TurnKind.DONE,
    TurnKind.BYE,
    TurnKind.ACK,
    TurnKind.PURPOSE,
}


def _body(plan: Plan) -> tuple[PlannedTurn, ...]:
    """The plan's turns without its intros, its two closing turns and acks.

    Its turns lose their `lead` and `purpose_first` marks, which the tests
    of the flow check on whole plans.
    """

    return tuple(
        replace(turn, lead=False, purpose_first=False)
        for turn in plan.turns
        if turn.kind not in _OUTSIDE_BODY
    )


def _of(session: SessionView, *labels: str) -> tuple[DisclosureView, ...]:
    """The session's disclosures of the labels, in the order given."""

    by_label = {
        disclosure.label: disclosure for disclosure in session.disclosures
    }

    return tuple(by_label[label] for label in labels)


def _asking(pack: LoadedPack, asks: bool) -> LoadedPack:
    """The pack with every speaker asking, or none."""

    return replace(
        pack,
        speakers={
            name: replace(speaker, asks=asks)
            for name, speaker in pack.speakers.items()
        },
    )


def _drawn(pack: LoadedPack, draw: Draw) -> LoadedPack:
    """The pack with every speaker's persona drawn by `draw`."""

    return replace(
        pack,
        speakers={
            name: replace(speaker, draw=draw)
            for name, speaker in pack.speakers.items()
        },
    )


def _session(
    *said: tuple[EntityView, Frame],
    riders: tuple[str, ...] = (),
    fees: dict[str, str] | None = None,
) -> SessionView:
    """Disclosures of the entities and frames given, `riders` marked.

    Those labelled in `fees` state the monthly fee at the value given; every
    other states a relation of its own, so it is half of no pair.
    """

    fees = fees or {}

    return SessionView(
        label="S-01",
        date="20 June 2024",
        disclosures=tuple(
            DisclosureView(
                f"d{number}",
                entity,
                "hasMonthlyFee" if f"d{number}" in fees else f"r{number}",
                fees.get(f"d{number}", "$5.00"),
                None,
                frame,
                f"d{number}" in riders,
            )
            for number, (entity, frame) in enumerate(said, start=1)
        ),
    )
