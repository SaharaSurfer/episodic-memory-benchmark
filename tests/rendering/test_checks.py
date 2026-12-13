import pytest

from mbench.packs.spec import SourceKind
from mbench.rendering.broker import RenderingFailure, SoftFailure
from mbench.rendering.broker_view import (
    DisclosureView,
    EntityView,
    Frame,
    SessionView,
)
from mbench.rendering.checks import (
    Rejection,
    SoftRejection,
    check_turn,
    soft_check,
)
from mbench.rendering.planner import Plan, PlannedTurn, TurnKind
from mbench.rendering.session_so_far import AcceptedTurn, SessionSoFar
from mbench.startup import Benchmark
from tests.rendering.scripts import stating

ACCOUNT = EntityView(
    handle="E1",
    type="DEPOSIT_ACCOUNT",
    mention="the savings account ending 4471",
    anchor_parts=("savings", "ending 4471"),
)
CASE = EntityView(
    handle="E2",
    type="SERVICE_CASE",
    mention="the dispute case 15967",
    anchor_parts=("dispute", "case 15967"),
)
CARD_ACCOUNT = EntityView(
    handle="E3",
    type="CARD_ACCOUNT",
    mention="the credit card account ending 3307",
    anchor_parts=("ending 3307",),
)
OPENING = Frame(
    action_type="OPEN_DEPOSIT_ACCOUNT",
    verb="opened {referent}",
    initiator="CLIENT",
    source="customer",
    source_kind=SourceKind.SPEAKER,
)
SESSION = SessionView(
    label="S-01",
    date="20 June 2024",
    disclosures=(
        DisclosureView(
            "d1", ACCOUNT, "hasMonthlyFee", "$5.00", None, OPENING, False
        ),
        DisclosureView(
            "d2", ACCOUNT, "hasOverdraftLimit", "$200.00", None, OPENING, False
        ),
        DisclosureView("d3", CASE, "isAbout", None, ACCOUNT, OPENING, False),
        DisclosureView(
            "d4",
            CARD_ACCOUNT,
            "paymentDueDay",
            "the 15th",
            None,
            OPENING,
            False,
        ),
        DisclosureView(
            "d5",
            CARD_ACCOUNT,
            "lastPaymentAmount",
            "$22.52",
            None,
            OPENING,
            False,
        ),
        DisclosureView(
            "d6",
            CARD_ACCOUNT,
            "hasPurchaseRate",
            "0.19%",
            None,
            OPENING,
            False,
        ),
        DisclosureView(
            "d7", CARD_ACCOUNT, "hasStatus", "pending", None, OPENING, False
        ),
        # A rider: its value is its entity's anchor part.
        DisclosureView(
            "d8", ACCOUNT, "hasNumber", "ending 4471", None, OPENING, False
        ),
    ),
)
# The checks read the session from the plan, never its turns.
PLAN = Plan(SESSION, ())


def _of(session: SessionView, *labels: str) -> tuple[DisclosureView, ...]:
    """The session's disclosures of the labels, in the order given."""

    by_label = {
        disclosure.label: disclosure for disclosure in session.disclosures
    }

    return tuple(by_label[label] for label in labels)


ACK = PlannedTurn("operator", TurnKind.ACK)
STATE = PlannedTurn("customer", TurnKind.STATE, _of(SESSION, "d1", "d2"))
# A state whose session holds a label, d2, it doesn't state.
STATE_D1 = PlannedTurn("customer", TurnKind.STATE, _of(SESSION, "d1"))
STATE_LINK = PlannedTurn("customer", TurnKind.STATE, _of(SESSION, "d3"))
STATE_D4 = PlannedTurn("customer", TurnKind.STATE, _of(SESSION, "d4"))
STATE_D5 = PlannedTurn("customer", TurnKind.STATE, _of(SESSION, "d5"))
RAISE = PlannedTurn("operator", TurnKind.RAISE, _of(SESSION, "d1"))


def _planned(kind: TurnKind, *labels: str) -> PlannedTurn:
    """A planned turn of the customer's, of the kind and labels given."""

    return PlannedTurn("customer", kind, _of(SESSION, *labels))


def _so_far(*said: tuple[str, PlannedTurn]) -> SessionSoFar:
    """The session once each planned turn is said, citing all it states."""

    so_far = SessionSoFar()
    for text, turn in said:
        so_far = so_far.accept(stating(turn, text), turn)

    return so_far


# The operator has asked about the savings account, the card account or the
# case: each is named, and nothing is stated.
ACCOUNT_RAISED = _so_far(
    ("What fee does your savings account ending 4471 have?", RAISE)
)
CASE_RAISED = _so_far(
    (
        "What is the dispute case 15967 about?",
        PlannedTurn("operator", TurnKind.RAISE, _of(SESSION, "d3")),
    )
)
CARD_RAISED = _so_far(
    (
        "When is the card account ending 3307 due?",
        PlannedTurn("operator", TurnKind.RAISE, _of(SESSION, "d4")),
    )
)


def _reply(*cited: str, text: str = "Right, about that.") -> str:
    """A well-formed reply citing the labels given."""

    labels = ", ".join(f'"{label}"' for label in cited)

    return f'{{"text": "{text}", "cited": [{labels}]}}'


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param("Sure, go on.", id="not-json"),
        pytest.param('["Sure, go on."]', id="not-an-object"),
        pytest.param('{"text": "Sure, go on."}', id="no-cited"),
        pytest.param(
            '{"text": "Sure.", "cited": [], "mood": "calm"}', id="third-field"
        ),
        pytest.param('{"text": 7, "cited": []}', id="text-not-a-string"),
        pytest.param('{"text": "Sure.", "cited": "d1"}', id="cited-a-string"),
        pytest.param('{"text": "Sure.", "cited": [1]}', id="cited-a-number"),
        pytest.param('{"text": "customer: Hi", "cited": []}', id="opens-id"),
        pytest.param(
            '{"text": " operator  : Hi", "cited": []}', id="opens-id-spaced"
        ),
        pytest.param('{"text": "a\\nb", "cited": []}', id="newline"),
        pytest.param('{"text": "a\\u2028b", "cited": []}', id="line-separator"),
        pytest.param('{"text": ":", "cited": []}', id="no-letter"),
        pytest.param('{"text": "  ", "cited": []}', id="blank"),
    ],
)
def test_a_reply_that_isn_t_a_turn_is_malformed(
    benchmark: Benchmark, reply: str
) -> None:
    assert check_turn(reply, ACK, PLAN, SessionSoFar(), benchmark.pack) == (
        Rejection(RenderingFailure.MALFORMED_TURN, ())
    )


def test_a_well_formed_reply_is_accepted_stripped(
    benchmark: Benchmark,
) -> None:
    reply = '{"text": "  Thanks, go on.\\n", "cited": []}'

    assert check_turn(reply, ACK, PLAN, SessionSoFar(), benchmark.pack) == (
        AcceptedTurn("operator", "Thanks, go on.", ())
    )


def test_a_speaker_id_later_in_the_line_is_accepted(
    benchmark: Benchmark,
) -> None:
    reply = '{"text": "I can pass that to the operator: fine?", "cited": []}'

    assert check_turn(reply, ACK, PLAN, SessionSoFar(), benchmark.pack) == (
        AcceptedTurn("operator", "I can pass that to the operator: fine?", ())
    )


def test_an_accepted_turn_s_citations_lose_their_repeats(
    benchmark: Benchmark,
) -> None:
    text = (
        "My savings account ending 4471 has a $5.00 monthly fee"
        " and a $200.00 overdraft limit."
    )
    reply = f'{{"text": "{text}", "cited": ["d2", "d1", "d2"]}}'

    assert check_turn(reply, STATE, PLAN, SessionSoFar(), benchmark.pack) == (
        AcceptedTurn("customer", text, ("d2", "d1"))
    )


@pytest.mark.parametrize(
    ("turn", "cited"),
    [
        pytest.param(
            STATE_D1,
            ("d1", "d2"),
            id="state-cites-a-later-turn-s-label",
        ),
        pytest.param(
            PlannedTurn("operator", TurnKind.RAISE, _of(SESSION, "d2")),
            ("d2",),
            id="raise-cites-its-topic",
        ),
        pytest.param(ACK, ("d2",), id="ack-cites-a-session-label"),
    ],
)
def test_a_session_label_not_the_turn_s_to_state_is_off_turn(
    benchmark: Benchmark, turn: PlannedTurn, cited: tuple[str, ...]
) -> None:
    assert check_turn(
        _reply(*cited), turn, PLAN, SessionSoFar(), benchmark.pack
    ) == Rejection(RenderingFailure.DISCLOSURE_OFF_TURN, ("d2",))


def test_a_state_s_label_left_uncited_is_unsaid(benchmark: Benchmark) -> None:
    reply = _reply(
        "d2", text="My savings account ending 4471 has a $200.00 overdraft."
    )

    assert check_turn(reply, STATE, PLAN, SessionSoFar(), benchmark.pack) == (
        Rejection(RenderingFailure.DISCLOSURE_UNSAID, ("d1",))
    )


def test_a_foreign_citation_is_found_before_an_off_turn_one(
    benchmark: Benchmark,
) -> None:
    reply = _reply("d2", "d99")

    assert check_turn(reply, ACK, PLAN, SessionSoFar(), benchmark.pack) == (
        Rejection(RenderingFailure.FOREIGN_CITATION, ("d99",))
    )


def test_an_off_turn_citation_is_found_before_an_unsaid_label(
    benchmark: Benchmark,
) -> None:
    assert check_turn(
        _reply("d2"),
        STATE_D1,
        PLAN,
        SessionSoFar(),
        benchmark.pack,
    ) == Rejection(RenderingFailure.DISCLOSURE_OFF_TURN, ("d2",))


@pytest.mark.parametrize(
    ("turn", "cited", "text", "so_far", "missing"),
    [
        pytest.param(
            STATE_D1,
            ("d1",),
            "That account has a $5 monthly fee.",
            ACCOUNT_RAISED,
            ("$5.00",),
            id="value-shortened",
        ),
        pytest.param(
            STATE_D1,
            ("d1",),
            "My savings account ending 4417 has a $5.00 monthly fee.",
            SessionSoFar(),
            ("ending 4471",),
            id="anchor-miscopied-at-first-naming",
        ),
        pytest.param(
            RAISE,
            (),
            "What fees does your account ending 4471 have?",
            SessionSoFar(),
            ("savings",),
            id="raise-names-without-an-anchor-part",
        ),
        pytest.param(
            STATE_LINK,
            ("d3",),
            "That case is about my savings account.",
            CASE_RAISED,
            ("ending 4471",),
            id="link-target-without-an-anchor-part",
        ),
        pytest.param(
            STATE_D4,
            ("d4",),
            "My payment is due on the 15Th.",
            CARD_RAISED,
            ("the 15th",),
            id="a-letter-past-the-first-changes-case",
        ),
    ],
)
def test_a_form_missing_from_the_text_is_not_verbatim(
    benchmark: Benchmark,
    turn: PlannedTurn,
    cited: tuple[str, ...],
    text: str,
    so_far: SessionSoFar,
    missing: tuple[str, ...],
) -> None:
    reply = _reply(*cited, text=text)

    assert check_turn(reply, turn, PLAN, so_far, benchmark.pack) == (
        Rejection(RenderingFailure.VALUE_NOT_VERBATIM, missing)
    )


@pytest.mark.parametrize(
    ("turn", "cited", "text", "so_far"),
    [
        pytest.param(
            STATE_D4,
            ("d4",),
            "The 15th is when that payment is due.",
            CARD_RAISED,
            id="first-letter-s-case-swapped",
        ),
        pytest.param(
            RAISE,
            (),
            "And what fees does that one have?",
            _so_far(
                (
                    "My savings account ending 4471 has a $200.00 overdraft.",
                    _planned(TurnKind.STATE, "d2"),
                )
            ),
            id="named-entity-referred-to-briefly",
        ),
        pytest.param(
            STATE_LINK,
            ("d3",),
            "That case is about my savings account ending 4471.",
            CASE_RAISED,
            id="link-names-its-target-in-full",
        ),
    ],
)
def test_a_turn_with_every_form_verbatim_is_accepted(
    benchmark: Benchmark,
    turn: PlannedTurn,
    cited: tuple[str, ...],
    text: str,
    so_far: SessionSoFar,
) -> None:
    reply = _reply(*cited, text=text)

    assert check_turn(reply, turn, PLAN, so_far, benchmark.pack) == (
        AcceptedTurn(turn.speaker, text, cited)
    )


def test_an_off_turn_citation_is_found_before_a_form_not_verbatim(
    benchmark: Benchmark,
) -> None:
    reply = _reply("d1", "d2", text="It has a $5 fee.")

    assert check_turn(
        reply, STATE_D1, PLAN, ACCOUNT_RAISED, benchmark.pack
    ) == Rejection(RenderingFailure.DISCLOSURE_OFF_TURN, ("d2",))


@pytest.mark.parametrize(
    ("turn", "cited", "text", "so_far", "runs"),
    [
        pytest.param(
            STATE_D5,
            ("d5",),
            "It was $22.52: the bill payment of 22 dollars and 52 pence.",
            CARD_RAISED,
            ("22", "52"),
            id="value-reformatted-on-a-later-mention",
        ),
        pytest.param(
            STATE_D4,
            ("d4",),
            "The card that ends in 3307 is due on the 15th.",
            CARD_RAISED,
            ("3307",),
            id="anchor-part-reworded",
        ),
        pytest.param(
            STATE_D4,
            ("d4",),
            "It is due on the 15th, or the 18th of next week.",
            CARD_RAISED,
            ("18",),
            id="number-added-to-the-facts",
        ),
        pytest.param(
            ACK,
            (),
            "Noted, $5.00 a month.",
            SessionSoFar(),
            ("5", "00"),
            id="value-no-turn-has-stated",
        ),
    ],
)
def test_a_number_outside_every_form_the_turn_may_say_is_not_verbatim(
    benchmark: Benchmark,
    turn: PlannedTurn,
    cited: tuple[str, ...],
    text: str,
    so_far: SessionSoFar,
    runs: tuple[str, ...],
) -> None:
    reply = _reply(*cited, text=text)

    assert check_turn(reply, turn, PLAN, so_far, benchmark.pack) == Rejection(
        RenderingFailure.VALUE_NOT_VERBATIM, runs, stray_numbers=True
    )


@pytest.mark.parametrize(
    ("turn", "cited", "text", "so_far"),
    [
        pytest.param(
            STATE_D4,
            ("d4",),
            "The card ending 3307 is due on the 15th.",
            CARD_RAISED,
            id="anchor-part-verbatim",
        ),
        pytest.param(
            ACK,
            (),
            "Noted, $5.00 a month.",
            _so_far(
                (
                    "My savings account ending 4471 has a $5.00 monthly fee.",
                    STATE_D1,
                )
            ),
            id="value-an-earlier-turn-stated",
        ),
        pytest.param(
            ACK,
            (),
            "Noted: case 15967, on the account ending 4471.",
            _so_far(
                (
                    "The dispute case 15967 is about my savings account"
                    " ending 4471.",
                    STATE_LINK,
                )
            ),
            id="anchor-parts-of-a-link-an-earlier-turn-stated",
        ),
        pytest.param(
            STATE_D5,
            ("d5",),
            "It was $22.52, so twenty-two dollars and change.",
            CARD_RAISED,
            id="number-spelled-out",
        ),
        pytest.param(
            RAISE,
            (),
            "Is the fee on the savings account ending 4471 still $5.00?",
            SessionSoFar(),
            id="raise-says-its-topic-s-value",
        ),
    ],
)
def test_a_number_inside_a_form_the_turn_may_say_is_accepted(
    benchmark: Benchmark,
    turn: PlannedTurn,
    cited: tuple[str, ...],
    text: str,
    so_far: SessionSoFar,
) -> None:
    reply = _reply(*cited, text=text)

    assert check_turn(
        reply, turn, PLAN, so_far, benchmark.pack
    ) == AcceptedTurn(turn.speaker, text, cited)


def test_a_form_missing_is_found_before_a_stray_number(
    benchmark: Benchmark,
) -> None:
    reply = _reply("d1", text="That account has a $5 fee, since the 18th.")

    assert check_turn(
        reply, STATE_D1, PLAN, ACCOUNT_RAISED, benchmark.pack
    ) == Rejection(RenderingFailure.VALUE_NOT_VERBATIM, ("$5.00",))


def test_a_speaker_s_repeated_opening_is_flagged_with_its_openings() -> None:
    earlier = _so_far(
        ("Hi, I'd like to ask about my account.", _planned(TurnKind.PURPOSE)),
        ("Sure, I can help.", ACK),
        ("Thanks. It has a $5.00 fee.", _planned(TurnKind.ACK)),
        ("Hi, I'd like a word.", _planned(TurnKind.ACK)),
    )
    turn = AcceptedTurn("customer", "HI -- I'D LIKE to know more.", ())

    assert soft_check(
        turn, _planned(TurnKind.ACK), earlier, PLAN
    ) == SoftRejection(
        SoftFailure.OPENING_REPEATED, ("hi i'd like", "thanks it has")
    )


def test_the_other_speaker_s_opening_is_not_repeated() -> None:
    earlier = _so_far(("Sure, I can help.", ACK))
    turn = AcceptedTurn("customer", "Sure, I can wait.", ())

    assert soft_check(turn, _planned(TurnKind.ACK), earlier, PLAN) is None


@pytest.mark.parametrize(
    ("text", "kind", "expected"),
    [
        pytest.param(
            "Its fee is $15.00?",
            TurnKind.STATE,
            SoftRejection(SoftFailure.FACT_ASKED, ()),
            id="asked",
        ),
        pytest.param(
            "I think it's $15.00.",
            TurnKind.STATE,
            SoftRejection(SoftFailure.FACT_HEDGED, ("I think",)),
            id="hedged",
        ),
        pytest.param(
            "Its fee is, if I'm NOT mistaken, $15.00.",
            TurnKind.STATE,
            SoftRejection(SoftFailure.FACT_HEDGED, ("if I'm NOT mistaken",)),
            id="hedged-in-another-case",
        ),
        pytest.param(
            "Its fee is $15.00, as confirmed.",
            TurnKind.STATE,
            SoftRejection(SoftFailure.FACT_HEDGED, ("confirm",)),
            id="hedge-opens-a-word",
        ),
        pytest.param(
            "Its fee is $15.00, Abi thinks.",
            TurnKind.STATE,
            None,
            id="mid-word",
        ),
        pytest.param("What's its fee?", TurnKind.RAISE, None, id="raise-asks"),
        pytest.param(
            "I think it's $15.00.", TurnKind.ACK, None, id="ack-hedges"
        ),
        pytest.param("Its fee is $15.00.", TurnKind.STATE, None, id="plain"),
    ],
)
def test_a_stating_turn_reads_as_a_fact(
    text: str, kind: TurnKind, expected: SoftRejection | None
) -> None:
    turn = AcceptedTurn("customer", text, ())

    assert soft_check(turn, _planned(kind), SessionSoFar(), PLAN) == expected


def test_a_question_is_flagged_before_a_hedge() -> None:
    turn = AcceptedTurn("customer", "I think it's $15.00?", ())

    assert soft_check(
        turn, _planned(TurnKind.STATE), SessionSoFar(), PLAN
    ) == SoftRejection(SoftFailure.FACT_ASKED, ())


def test_a_repeated_opening_is_flagged_before_a_hedge() -> None:
    earlier = _so_far(("I think so, yes.", _planned(TurnKind.ACK)))
    turn = AcceptedTurn("customer", "I think so: it's $15.00.", ())

    assert soft_check(
        turn, _planned(TurnKind.STATE), earlier, PLAN
    ) == SoftRejection(SoftFailure.OPENING_REPEATED, ("i think so",))


# The operator stated the card's rate, status and fee and the savings
# account's number earlier in the session.
OPERATOR_STATE_TURNS = (
    (
        "Its fee is $22.52.",
        PlannedTurn("operator", TurnKind.STATE, _of(SESSION, "d5")),
    ),
    (
        "It is pending at 0.19%.",
        PlannedTurn("operator", TurnKind.STATE, _of(SESSION, "d6", "d7")),
    ),
    (
        "That is the account ending 4471.",
        PlannedTurn("operator", TurnKind.STATE, _of(SESSION, "d8")),
    ),
)
OPERATOR_STATED = _so_far(*OPERATOR_STATE_TURNS)


@pytest.mark.parametrize(
    ("turn", "text", "echoed"),
    [
        pytest.param(
            _planned(TurnKind.STATE, "d4"),
            "It is due on the 15th, 0.19% for that one.",
            ("0.19%",),
            id="state-repeats-another-fact-s-value",
        ),
        pytest.param(
            _planned(TurnKind.ACK),
            "Noted on that pending payment.",
            ("pending",),
            id="value-word-used-as-a-reference",
        ),
        pytest.param(
            _planned(TurnKind.ACK),
            "So 0.19% then, after $22.52.",
            ("$22.52", "0.19%"),
            id="values-in-the-order-stated",
        ),
        pytest.param(
            _planned(TurnKind.ACK),
            "Pending, then.",
            ("pending",),
            id="first-letter-s-case-swapped",
        ),
    ],
)
def test_a_value_the_other_speaker_stated_is_echoed(
    turn: PlannedTurn, text: str, echoed: tuple[str, ...]
) -> None:
    cited = tuple(disclosure.label for disclosure in turn.disclosures)
    accepted = AcceptedTurn("customer", text, cited)

    assert soft_check(accepted, turn, OPERATOR_STATED, PLAN) == (
        SoftRejection(SoftFailure.VALUE_ECHOED, echoed)
    )


@pytest.mark.parametrize(
    ("turn", "text"),
    [
        pytest.param(
            _planned(TurnKind.NOTICE, "d6"),
            "Hold on, 0.19% and $22.52 don't match.",
            id="notice-names-both-figures",
        ),
        pytest.param(
            _planned(TurnKind.UNRESOLVED, "d6"),
            "I can't say if 0.19% or $22.52 is right.",
            id="unresolved-names-both-figures",
        ),
        pytest.param(
            _planned(TurnKind.ACK),
            "Thanks, the account ending 4471 then.",
            id="value-is-an-anchor-part",
        ),
        pytest.param(
            _planned(TurnKind.ACK),
            "It moved pendingly.",
            id="value-inside-a-longer-word",
        ),
        pytest.param(
            _planned(TurnKind.STATE, "d6"),
            "Its rate is 0.19%.",
            id="value-planned-for-this-turn",
        ),
    ],
)
def test_a_value_not_the_other_speaker_s_to_echo_is_nothing(
    turn: PlannedTurn, text: str
) -> None:
    cited = tuple(disclosure.label for disclosure in turn.disclosures)
    accepted = AcceptedTurn("customer", text, cited)

    assert soft_check(accepted, turn, OPERATOR_STATED, PLAN) is None


def test_a_value_repeated_by_the_speaker_who_stated_it_is_nothing() -> None:
    turn = AcceptedTurn("operator", "To repeat, 0.19% and pending.", ())

    assert (
        soft_check(
            turn,
            ACK,
            OPERATOR_STATED,
            PLAN,
        )
        is None
    )


def test_a_repeated_opening_is_flagged_before_an_echo() -> None:
    earlier = _so_far(
        *OPERATOR_STATE_TURNS,
        ("Noted, thanks for that.", _planned(TurnKind.ACK)),
    )
    turn = AcceptedTurn("customer", "Noted, thanks for the 0.19%.", ())

    assert soft_check(
        turn, _planned(TurnKind.ACK), earlier, PLAN
    ) == SoftRejection(SoftFailure.OPENING_REPEATED, ("noted thanks for",))
