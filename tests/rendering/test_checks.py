import pytest

from mbench.packs.spec import SourceKind
from mbench.rendering.broker import RenderingFailure
from mbench.rendering.broker_view import (
    DisclosureView,
    EntityView,
    Frame,
    SessionView,
)
from mbench.rendering.checks import (
    AcceptedTurn,
    Rejection,
    check_turn,
    named_after,
)
from mbench.rendering.planner import PlannedTurn, TurnKind
from mbench.startup import Benchmark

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
    ),
)
ACK = PlannedTurn("operator", TurnKind.ACK, ())
STATE = PlannedTurn("customer", TurnKind.STATE, ("d1", "d2"))
# A state whose session holds a label, d2, it doesn't state.
STATE_D1 = PlannedTurn("customer", TurnKind.STATE, ("d1",))
STATE_LINK = PlannedTurn("customer", TurnKind.STATE, ("d3",))
STATE_D4 = PlannedTurn("customer", TurnKind.STATE, ("d4",))
RAISE = PlannedTurn("operator", TurnKind.RAISE, ("d1",))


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
    assert check_turn(reply, ACK, SESSION, frozenset(), benchmark.pack) == (
        Rejection(RenderingFailure.MALFORMED_TURN, ())
    )


def test_a_well_formed_reply_is_accepted_stripped(
    benchmark: Benchmark,
) -> None:
    reply = '{"text": "  Thanks, go on.\\n", "cited": []}'

    assert check_turn(reply, ACK, SESSION, frozenset(), benchmark.pack) == (
        AcceptedTurn("operator", "Thanks, go on.", ())
    )


def test_a_speaker_id_later_in_the_line_is_accepted(
    benchmark: Benchmark,
) -> None:
    reply = '{"text": "I can pass that to the operator: fine?", "cited": []}'

    assert check_turn(reply, ACK, SESSION, frozenset(), benchmark.pack) == (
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

    assert check_turn(reply, STATE, SESSION, frozenset(), benchmark.pack) == (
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
            PlannedTurn("operator", TurnKind.RAISE, ("d2",)),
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
        _reply(*cited), turn, SESSION, frozenset(), benchmark.pack
    ) == Rejection(RenderingFailure.DISCLOSURE_OFF_TURN, ("d2",))


def test_a_state_s_label_left_uncited_is_unsaid(benchmark: Benchmark) -> None:
    reply = _reply(
        "d2", text="My savings account ending 4471 has a $200.00 overdraft."
    )

    assert check_turn(reply, STATE, SESSION, frozenset(), benchmark.pack) == (
        Rejection(RenderingFailure.DISCLOSURE_UNSAID, ("d1",))
    )


def test_a_foreign_citation_is_found_before_an_off_turn_one(
    benchmark: Benchmark,
) -> None:
    reply = _reply("d2", "d99")

    assert check_turn(reply, ACK, SESSION, frozenset(), benchmark.pack) == (
        Rejection(RenderingFailure.FOREIGN_CITATION, ("d99",))
    )


def test_an_off_turn_citation_is_found_before_an_unsaid_label(
    benchmark: Benchmark,
) -> None:
    assert check_turn(
        _reply("d2"), STATE_D1, SESSION, frozenset(), benchmark.pack
    ) == Rejection(RenderingFailure.DISCLOSURE_OFF_TURN, ("d2",))


@pytest.mark.parametrize(
    ("turn", "cited", "text", "named", "missing"),
    [
        pytest.param(
            STATE_D1,
            ("d1",),
            "That account has a $5 monthly fee.",
            frozenset({"E1"}),
            ("$5.00",),
            id="value-shortened",
        ),
        pytest.param(
            STATE_D1,
            ("d1",),
            "My savings account ending 4417 has a $5.00 monthly fee.",
            frozenset(),
            ("ending 4471",),
            id="anchor-miscopied-at-first-naming",
        ),
        pytest.param(
            RAISE,
            (),
            "What fees does your account ending 4471 have?",
            frozenset(),
            ("savings",),
            id="raise-names-without-an-anchor-part",
        ),
        pytest.param(
            STATE_LINK,
            ("d3",),
            "That case is about my savings account.",
            frozenset({"E2"}),
            ("ending 4471",),
            id="link-target-without-an-anchor-part",
        ),
        pytest.param(
            STATE_D4,
            ("d4",),
            "My payment is due on the 15Th.",
            frozenset({"E3"}),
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
    named: frozenset[str],
    missing: tuple[str, ...],
) -> None:
    reply = _reply(*cited, text=text)

    assert check_turn(reply, turn, SESSION, named, benchmark.pack) == (
        Rejection(RenderingFailure.VALUE_NOT_VERBATIM, missing)
    )


@pytest.mark.parametrize(
    ("turn", "cited", "text", "named"),
    [
        pytest.param(
            STATE_D4,
            ("d4",),
            "The 15th is when that payment is due.",
            frozenset({"E3"}),
            id="first-letter-s-case-swapped",
        ),
        pytest.param(
            RAISE,
            (),
            "And what fees does that one have?",
            frozenset({"E1"}),
            id="named-entity-referred-to-briefly",
        ),
    ],
)
def test_a_turn_with_every_form_verbatim_is_accepted(
    benchmark: Benchmark,
    turn: PlannedTurn,
    cited: tuple[str, ...],
    text: str,
    named: frozenset[str],
) -> None:
    reply = _reply(*cited, text=text)

    assert check_turn(reply, turn, SESSION, named, benchmark.pack) == (
        AcceptedTurn(turn.speaker, text, cited)
    )


def test_a_cited_link_names_its_target_once_accepted(
    benchmark: Benchmark,
) -> None:
    text = "That case is about my savings account ending 4471."
    accepted = check_turn(
        _reply("d3", text=text), STATE_LINK, SESSION, {"E2"}, benchmark.pack
    )

    assert accepted == AcceptedTurn("customer", text, ("d3",))
    assert named_after(accepted, STATE_LINK, SESSION, {"E3"}) == {
        "E1",
        "E2",
        "E3",
    }


def test_an_off_turn_citation_is_found_before_a_form_not_verbatim(
    benchmark: Benchmark,
) -> None:
    reply = _reply("d1", "d2", text="It has a $5 fee.")

    assert check_turn(
        reply, STATE_D1, SESSION, frozenset({"E1"}), benchmark.pack
    ) == Rejection(RenderingFailure.DISCLOSURE_OFF_TURN, ("d2",))
