import pytest

from mbench.packs.spec import SourceKind
from mbench.rendering.broker import RenderingFailure
from mbench.rendering.broker_view import (
    DisclosureView,
    EntityView,
    Frame,
    SessionView,
)
from mbench.rendering.checks import AcceptedTurn, Rejection, check_turn
from mbench.rendering.planner import PlannedTurn, TurnKind
from mbench.startup import Benchmark

ACCOUNT = EntityView(
    handle="E1",
    type="DEPOSIT_ACCOUNT",
    mention="the savings account ending 4471",
    anchor_parts=("savings", "ending 4471"),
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
    ),
)
ACK = PlannedTurn("operator", TurnKind.ACK, ())
STATE = PlannedTurn("customer", TurnKind.STATE, ("d1", "d2"))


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
