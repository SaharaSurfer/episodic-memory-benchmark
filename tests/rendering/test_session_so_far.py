from mbench.packs.spec import SourceKind
from mbench.rendering.broker_view import DisclosureView, EntityView, Frame
from mbench.rendering.planner import PlannedTurn, TurnKind
from mbench.rendering.session_so_far import (
    AcceptedTurn,
    Line,
    SessionSoFar,
)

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
OPENING = Frame(
    action_type="OPEN_DEPOSIT_ACCOUNT",
    verb="opened {referent}",
    initiator="CLIENT",
    source="customer",
    source_kind=SourceKind.SPEAKER,
)
FEE = DisclosureView(
    "d1", ACCOUNT, "hasMonthlyFee", "$5.00", None, OPENING, False
)
LIMIT = DisclosureView(
    "d2", ACCOUNT, "hasOverdraftLimit", "$200.00", None, OPENING, False
)
LINK = DisclosureView("d3", CASE, "isAbout", None, ACCOUNT, OPENING, False)

INTRO = PlannedTurn("operator", TurnKind.INTRO)
RAISE_LINK = PlannedTurn("operator", TurnKind.RAISE, (LINK,))
STATE_LINK = PlannedTurn("customer", TurnKind.STATE, (LINK,))
STATE_FEES = PlannedTurn("customer", TurnKind.STATE, (LIMIT, FEE))

GREETING = AcceptedTurn("operator", "Hello, Sam here.", ())
ASKED = AcceptedTurn("operator", "What is the dispute case 15967 about?", ())
LINKED = AcceptedTurn(
    "customer", "It is about my savings account ending 4471.", ("d3",)
)
FEES = AcceptedTurn(
    "customer", "Its fee is $5.00 and its limit $200.00.", ("d1", "d2")
)


def test_a_session_so_far_starts_with_nothing_said() -> None:
    so_far = SessionSoFar()

    assert so_far.turns == ()
    assert so_far.named == frozenset()
    assert so_far.stated == ()
    assert so_far.transcript == ()


def test_accepting_a_turn_leaves_the_session_so_far_it_came_from() -> None:
    before = SessionSoFar()

    after = before.accept(GREETING, INTRO)

    assert before == SessionSoFar()
    assert [(said.accepted, said.turn) for said in after.turns] == [
        (GREETING, INTRO)
    ]


def test_a_raise_names_its_topic_s_entity_but_not_a_link_s_target() -> None:
    so_far = SessionSoFar().accept(ASKED, RAISE_LINK)

    assert so_far.named == {"E2"}
    assert so_far.stated == ()


def test_a_state_names_its_entities_and_the_targets_it_cited() -> None:
    so_far = SessionSoFar().accept(GREETING, INTRO).accept(LINKED, STATE_LINK)

    assert so_far.named == {"E1", "E2"}


def test_the_stated_disclosures_are_each_state_s_in_the_order_said() -> None:
    so_far = (
        SessionSoFar()
        .accept(ASKED, RAISE_LINK)
        .accept(LINKED, STATE_LINK)
        .accept(FEES, STATE_FEES)
    )

    assert so_far.stated == (LINK, LIMIT, FEE)


def test_the_transcript_is_each_accepted_turn_s_speaker_and_text() -> None:
    so_far = SessionSoFar().accept(ASKED, RAISE_LINK).accept(LINKED, STATE_LINK)

    assert so_far.transcript == (
        Line("operator", "What is the dispute case 15967 about?"),
        Line("customer", "It is about my savings account ending 4471."),
    )
