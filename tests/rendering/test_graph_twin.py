import json
from collections.abc import Callable, Mapping
from datetime import date
from decimal import Decimal
from typing import Any, cast

import pytest

from mbench.core.folds.graph import fold_trace
from mbench.core.records.ids import NodeId
from mbench.core.records.log import READ, Disclosure, Link, SessionRow
from mbench.core.values.day_offset import DayOffset
from mbench.core.values.protocol import ValueClass
from mbench.packs.finance import values as finance
from mbench.packs.spec import LoadedPack
from mbench.rendering.graph_twin import GraphTwin, graph_twin
from tests.core.records.handmade import OPEN_ACCOUNT, disclosure_of
from tests.packs.finance.shapes import load_finance
from tests.rendering.graph_twin_parser import (
    TwinParseError,
    assert_round_trips,
    parse_graph_twin,
    read_oracle_text,
)
from tests.testpack.pack import LOADED_PACK
from tests.testpack.values import (
    ACTIVE,
    INACTIVE,
    LOCKED,
    DepositKind,
    InterestRate,
    LastFour,
    ProductName,
)

ACCOUNT = NodeId("q81zk")
OTHER_ACCOUNT = NodeId("w3bn8")
CARD = NodeId("7c0kx")
TRANSACTION = NodeId("t4x8p")

DATES = {
    1: date(2022, 7, 4),
    2: date(2022, 7, 15),
    3: date(2022, 8, 4),
    8: date(2022, 7, 15),
    10: date(2022, 8, 4),
    11: date(2022, 12, 28),
    12: date(2023, 1, 3),
}


def _said(
    relation: str,
    value: ValueClass | Link,
    node_id: str,
    *,
    entity: NodeId = ACCOUNT,
    session: int = 1,
    action_type: str = OPEN_ACCOUNT,
) -> Disclosure:
    return disclosure_of(
        entity,
        relation,
        value,
        session=session,
        action_type=action_type,
        node_id=NodeId(node_id),
    )


def _dated(*indices: int) -> dict[int, SessionRow]:
    return {index: SessionRow(index, date=DATES[index]) for index in indices}


def _lines(
    sessions: Mapping[int, SessionRow],
    *disclosures: Disclosure,
    pack: LoadedPack = LOADED_PACK,
) -> tuple[str, ...]:
    """Write the log's graph twin, check it parses back, give its lines."""

    graph = fold_trace(disclosures, pack)
    lines = graph_twin(graph, sessions).lines

    assert_round_trips(lines, graph, pack, _dates(sessions))

    return lines


def _dates(sessions: Mapping[int, SessionRow]) -> dict[int, date]:
    """Each session's date, which a hand-made table always has."""

    return {index: cast(date, row.date) for index, row in sessions.items()}


def test_a_session_gives_one_block_of_its_first_values_as_stored() -> None:
    lines = _lines(
        _dated(1),
        _said("kind", DepositKind("savings"), "h7c2m"),
        _said("lastFour", LastFour("0471"), "b0rq3"),
        _said("hasInterestRate", InterestRate(Decimal("26.40")), "h2wp4"),
        _said(
            "lastFour",
            LastFour("9012"),
            "c5j1x",
            entity=CARD,
            action_type="ISSUE_CARD",
        ),
    )

    assert lines == (
        '{"id": "S-01", "date": "4 July 2022", "edges": ['
        '{"source": {"type": "DEPOSIT_ACCOUNT", "id": "q81zk"},'
        ' "relation": "kind", "target": {"id": "h7c2m", "value": "savings"}},'
        ' {"source": {"type": "DEPOSIT_ACCOUNT", "id": "q81zk"},'
        ' "relation": "lastFour", "target": {"id": "b0rq3", "value": "0471"}},'
        ' {"source": {"type": "DEPOSIT_ACCOUNT", "id": "q81zk"},'
        ' "relation": "hasInterestRate",'
        ' "target": {"id": "h2wp4", "value": "26.40"}},'
        ' {"source": {"type": "PAYMENT_CARD", "id": "7c0kx"},'
        ' "relation": "lastFour", "target": {"id": "c5j1x", "value": "9012"}}'
        "]}\n",
    )


def test_every_session_gets_a_block_in_index_order() -> None:
    # The table's rows out of order, and session 2 with nothing said in it.
    lines = _lines(
        {**_dated(3), **_dated(1), **_dated(2)},
        _said("lastFour", LastFour("0471"), "b0rq3"),
        _said(
            "lastFour",
            LastFour("8203"),
            "m7a2c",
            entity=OTHER_ACCOUNT,
            session=3,
        ),
    )

    assert lines == (
        '{"id": "S-01", "date": "4 July 2022", "edges": ['
        '{"source": {"type": "DEPOSIT_ACCOUNT", "id": "q81zk"},'
        ' "relation": "lastFour",'
        ' "target": {"id": "b0rq3", "value": "0471"}}]}\n',
        '{"id": "S-02", "date": "15 July 2022", "edges": []}\n',
        '{"id": "S-03", "date": "4 August 2022", "edges": ['
        '{"source": {"type": "DEPOSIT_ACCOUNT", "id": "w3bn8"},'
        ' "relation": "lastFour",'
        ' "target": {"id": "m7a2c", "value": "8203"}}]}\n',
    )


def test_a_later_write_is_a_new_value_node_in_its_own_sessions_block() -> None:
    lines = _lines(
        _dated(1, 2),
        _said("hasInterestRate", InterestRate(Decimal("4.25")), "h2wp4"),
        _said(
            "hasInterestRate",
            InterestRate(Decimal("3.90")),
            "t5n2a",
            session=2,
            action_type="REPRICE_DEPOSIT_ACCOUNT",
        ),
    )

    assert lines[1] == (
        '{"id": "S-02", "date": "15 July 2022", "edges": ['
        '{"source": {"type": "DEPOSIT_ACCOUNT", "id": "q81zk"},'
        ' "relation": "hasInterestRate",'
        ' "target": {"id": "t5n2a", "value": "3.90"}}]}\n'
    )


@pytest.mark.parametrize(
    ("name", "written"),
    [
        pytest.param(
            'Saver "Plus" \\ 2', '"Saver \\"Plus\\" \\\\ 2"', id="escaped"
        ),
        pytest.param("Épargne Plus", '"Épargne Plus"', id="non-ascii"),
    ],
)
def test_a_value_is_written_as_json_that_reads_back_to_it(
    name: str, written: str
) -> None:
    [line] = _lines(_dated(1), _said("productName", ProductName(name), "p4k9d"))

    assert f'"value": {written}' in line
    [edge] = json.loads(line)["edges"]
    assert edge["target"]["value"] == name


def test_an_undated_session_table_is_refused() -> None:
    sessions = {**_dated(1), 2: SessionRow(2)}

    with pytest.raises(ValueError, match="session 2 has no date"):
        _lines(sessions, _said("lastFour", LastFour("0471"), "b0rq3"))


def test_an_init_with_a_link_gives_a_structural_edge_where_the_log_has_it() -> (
    None
):
    lines = _lines(
        _dated(1, 2),
        _said("lastFour", LastFour("0471"), "b0rq3"),
        *(
            _said(
                relation,
                value,
                node_id,
                entity=CARD,
                session=2,
                action_type="ISSUE_CARD",
            )
            for relation, value, node_id in (
                ("lastFour", LastFour("9012"), "c5j1x"),
                ("hasCorrespondingAccount", Link(ACCOUNT), "l1nk0"),
                ("hasStatus", INACTIVE, "s3t9v"),
            )
        ),
    )

    assert lines[1] == (
        '{"id": "S-02", "date": "15 July 2022", "edges": ['
        '{"source": {"type": "PAYMENT_CARD", "id": "7c0kx"},'
        ' "relation": "lastFour", "target": {"id": "c5j1x", "value": "9012"}},'
        ' {"source": {"type": "PAYMENT_CARD", "id": "7c0kx"},'
        ' "relation": "hasCorrespondingAccount",'
        ' "target": {"type": "DEPOSIT_ACCOUNT", "id": "q81zk"}},'
        ' {"source": {"type": "PAYMENT_CARD", "id": "7c0kx"},'
        ' "relation": "hasStatus",'
        ' "target": {"id": "s3t9v", "value": "inactive"}}'
        "]}\n"
    )


def test_a_read_gives_a_said_in_edge_per_value_in_its_own_block() -> None:
    lines = _lines(
        _dated(1, 2, 3),
        _said("lastFour", LastFour("0471"), "b0rq3"),
        _said("hasInterestRate", InterestRate(Decimal("4.25")), "h2wp4"),
        # The READ's own node ids are never written: it makes no node.
        _said(
            "hasInterestRate",
            InterestRate(Decimal("4.25")),
            "r0000",
            session=3,
            action_type=READ,
        ),
        _said(
            "lastFour", LastFour("0471"), "r0001", session=3, action_type=READ
        ),
    )

    assert lines == (
        '{"id": "S-01", "date": "4 July 2022", "edges": ['
        '{"source": {"type": "DEPOSIT_ACCOUNT", "id": "q81zk"},'
        ' "relation": "lastFour", "target": {"id": "b0rq3", "value": "0471"}},'
        ' {"source": {"type": "DEPOSIT_ACCOUNT", "id": "q81zk"},'
        ' "relation": "hasInterestRate",'
        ' "target": {"id": "h2wp4", "value": "4.25"}}'
        "]}\n",
        '{"id": "S-02", "date": "15 July 2022", "edges": []}\n',
        '{"id": "S-03", "date": "4 August 2022", "edges": ['
        '{"source": {"id": "h2wp4", "value": "4.25"}, "relation": "saidIn",'
        ' "target": {"id": "S-03", "date": "4 August 2022"}},'
        ' {"source": {"id": "b0rq3", "value": "0471"}, "relation": "saidIn",'
        ' "target": {"id": "S-03", "date": "4 August 2022"}}'
        "]}\n",
    )


REPORTED_FRAUD_BLOCK = (
    '{"id": "S-10", "date": "4 August 2022", "edges": ['
    '{"source": {"type": "CARD_ACCOUNT", "id": "q81zk"},'
    ' "relation": "hasInterestRate",'
    ' "target": {"id": "h2wp4", "value": "26.40"}},'
    ' {"source": {"type": "SERVICE_CASE", "id": "m2td9"},'
    ' "relation": "kind", "target": {"id": "q9ex1", "value": "fraud_report"}},'
    ' {"source": {"type": "SERVICE_CASE", "id": "m2td9"},'
    ' "relation": "caseNumber", "target": {"id": "4tzr7", "value": "30551"}},'
    ' {"source": {"type": "SERVICE_CASE", "id": "m2td9"},'
    ' "relation": "isAbout",'
    ' "target": {"type": "PAYMENT_CARD", "id": "7c0kx"}},'
    ' {"source": {"type": "SERVICE_CASE", "id": "m2td9"},'
    ' "relation": "hasStatus", "target": {"id": "m7a2c", "value": "open"}},'
    ' {"source": {"type": "PAYMENT_CARD", "id": "7c0kx"},'
    ' "relation": "hasStatus", "target": {"id": "b0rq3", "value": "locked"}}'
    "]}\n"
)


def test_a_reprice_a_fraud_report_and_a_card_lock_give_one_block() -> None:
    card_account, case = NodeId("q81zk"), NodeId("m2td9")
    # The card account and the card exist before the session touches them.
    earlier = (
        _said(
            "hasInterestRate",
            finance.InterestRate(Decimal("24.90")),
            "t5n2a",
            entity=card_account,
            session=8,
            action_type="OPEN_CARD_ACCOUNT",
        ),
        _said(
            "hasStatus",
            finance.ACTIVE,
            "a4c7e",
            entity=CARD,
            session=8,
            action_type="ISSUE_CARD",
        ),
    )
    s10 = (
        _said(
            "hasInterestRate",
            finance.InterestRate(Decimal("26.40")),
            "h2wp4",
            entity=card_account,
            session=10,
            action_type="REPRICE_CARD_ACCOUNT",
        ),
        # The fraud report's four disclosures, its link among them.
        *(
            _said(
                relation,
                value,
                node_id,
                entity=case,
                session=10,
                action_type="REPORT_FRAUD",
            )
            for relation, value, node_id in (
                ("kind", finance.FRAUD_REPORT, "q9ex1"),
                ("caseNumber", finance.ReferenceNumber("30551"), "4tzr7"),
                ("isAbout", Link(CARD), "l1nk0"),
                ("hasStatus", finance.OPEN, "m7a2c"),
            )
        ),
        _said(
            "hasStatus",
            finance.LOCKED,
            "b0rq3",
            entity=CARD,
            session=10,
            action_type="LOCK_CARD",
        ),
    )

    lines = _lines(_dated(8, 10), *earlier, *s10, pack=load_finance())

    assert lines[1] == REPORTED_FRAUD_BLOCK


def _purchase(offset: int, *, session: int) -> tuple[Disclosure, ...]:
    """A card purchase made in the session, effective `offset` days on."""

    return tuple(
        _said(
            relation,
            value,
            node_id,
            entity=TRANSACTION,
            session=session,
            action_type="POST_CARD_TRANSACTION",
        )
        for relation, value, node_id in (
            ("amount", finance.MonetaryAmount(Decimal("42.10")), "a9m3d"),
            ("effectiveDate", DayOffset(Decimal(offset)), "e2f6g"),
        )
    )


@pytest.mark.parametrize(
    ("session", "offset", "said"),
    [
        (10, 0, "4 August 2022"),
        (10, 30, "3 September 2022"),
        (10, -7, "28 July 2022"),
        (11, 5, "2 January 2023"),
        (12, -7, "27 December 2022"),
    ],
)
def test_a_day_offset_is_written_as_its_sessions_date_plus_the_offset(
    session: int, offset: int, said: str
) -> None:
    lines = _lines(
        _dated(session),
        *_purchase(offset, session=session),
        pack=load_finance(),
    )

    # The amount beside it is still written as stored.
    assert lines[0].endswith(
        '"edges": ['
        '{"source": {"type": "TRANSACTION", "id": "t4x8p"},'
        ' "relation": "amount", "target": {"id": "a9m3d", "value": "42.10"}},'
        ' {"source": {"type": "TRANSACTION", "id": "t4x8p"},'
        ' "relation": "effectiveDate",'
        f' "target": {{"id": "e2f6g", "value": "{said}"}}}}'
        "]}\n"
    )


def test_a_later_mention_of_a_day_offset_says_its_creating_sessions_date() -> (
    None
):
    read = _said(
        "effectiveDate",
        DayOffset(Decimal(5)),
        "r0000",
        entity=TRANSACTION,
        session=12,
        action_type=READ,
    )

    lines = _lines(
        _dated(11, 12), *_purchase(5, session=11), read, pack=load_finance()
    )

    assert lines[1] == (
        '{"id": "S-12", "date": "3 January 2023", "edges": ['
        '{"source": {"id": "e2f6g", "value": "2 January 2023"},'
        ' "relation": "saidIn",'
        ' "target": {"id": "S-12", "date": "3 January 2023"}}'
        "]}\n"
    )


def _repriced(rate: str, node_id: str, session: int = 2) -> Disclosure:
    """The account's rate written in the session by a reprice."""

    return _said(
        "hasInterestRate",
        InterestRate(Decimal(rate)),
        node_id,
        session=session,
        action_type="REPRICE_DEPOSIT_ACCOUNT",
    )


OPENED_AT_4_25 = _said(
    "hasInterestRate", InterestRate(Decimal("4.25")), "h2wp4"
)


def test_a_conflict_is_two_value_edges_in_the_order_of_its_disclosures() -> (
    None
):
    disclosures = (
        OPENED_AT_4_25,
        _repriced("3.75", "k3v8n"),
        _repriced("3.60", "p0d5r"),
    )

    lines = _lines(_dated(1, 2), *disclosures)

    assert lines[1] == (
        '{"id": "S-02", "date": "15 July 2022", "edges": ['
        '{"source": {"type": "DEPOSIT_ACCOUNT", "id": "q81zk"},'
        ' "relation": "hasInterestRate",'
        ' "target": {"id": "k3v8n", "value": "3.75"}},'
        ' {"source": {"type": "DEPOSIT_ACCOUNT", "id": "q81zk"},'
        ' "relation": "hasInterestRate",'
        ' "target": {"id": "p0d5r", "value": "3.60"}}'
        "]}\n"
    )


def test_an_agreeing_double_disclosure_is_one_value_edge() -> None:
    # The second disclosure's node id is never written: it makes no node.
    lines = _lines(
        _dated(1, 2),
        OPENED_AT_4_25,
        _repriced("3.90", "t5n2a"),
        _repriced("3.90", "x0000"),
    )

    assert lines[1] == (
        '{"id": "S-02", "date": "15 July 2022", "edges": ['
        '{"source": {"type": "DEPOSIT_ACCOUNT", "id": "q81zk"},'
        ' "relation": "hasInterestRate",'
        ' "target": {"id": "t5n2a", "value": "3.90"}}'
        "]}\n"
    )


def test_a_status_returning_to_a_value_is_a_new_node_with_a_new_id() -> None:
    said_dates = {1: "4 July 2022", 2: "15 July 2022", 3: "4 August 2022"}

    def status(value: str, node_id: str, session: int) -> str:
        return (
            f'{{"id": "S-0{session}", "date": "{said_dates[session]}",'
            ' "edges": [{"source": {"type": "PAYMENT_CARD", "id": "7c0kx"},'
            ' "relation": "hasStatus",'
            f' "target": {{"id": "{node_id}", "value": "{value}"}}}}'
            "]}\n"
        )

    moves = (
        (ACTIVE, "a4c7e", 1, "ISSUE_CARD"),
        (LOCKED, "b0rq3", 2, "LOCK_CARD"),
        (ACTIVE, "d8k2w", 3, "UNLOCK_CARD"),
    )

    lines = _lines(
        _dated(1, 2, 3),
        *(
            _said(
                "hasStatus",
                value,
                node_id,
                entity=CARD,
                session=session,
                action_type=action_type,
            )
            for value, node_id, session, action_type in moves
        ),
    )

    assert lines == (
        status("active", "a4c7e", 1),
        status("locked", "b0rq3", 2),
        status("active", "d8k2w", 3),
    )


def _edited(line: str, edit: Callable[[list[Any]], None]) -> str:
    """The block line with its edges edited by hand."""

    block = json.loads(line)
    edit(block["edges"])

    return json.dumps(block, separators=(", ", ": ")) + "\n"


# A rate and a last four said in S-01, the rate re-said in S-02.
RE_SAID = (
    OPENED_AT_4_25,
    _said("lastFour", LastFour("0471"), "b0rq3"),
    _said("hasInterestRate", InterestRate(Decimal("4.25")), "r0000", session=2),
)


def test_a_repeat_that_differs_from_its_first_writing_is_refused() -> None:
    first, second = _lines(_dated(1, 2), *RE_SAID)

    def misquote(edges: list[Any]) -> None:
        edges[0]["source"]["value"] = "4.26"

    with pytest.raises(TwinParseError, match="node h2wp4 differs"):
        parse_graph_twin(
            (first, _edited(second, misquote)),
            LOADED_PACK,
            _dates(_dated(1, 2)),
        )


@pytest.mark.parametrize(
    "edit",
    [
        pytest.param(lambda edges: edges.pop(1), id="dropped"),
        pytest.param(lambda edges: edges.append(edges[1]), id="doubled"),
    ],
)
def test_a_twin_with_an_edge_dropped_or_doubled_does_not_round_trip(
    edit: Callable[[list[Any]], None],
) -> None:
    first, second = _lines(_dated(1, 2), *RE_SAID)
    graph = fold_trace(RE_SAID, LOADED_PACK)

    with pytest.raises(AssertionError):
        assert_round_trips(
            (_edited(first, edit), second),
            graph,
            LOADED_PACK,
            _dates(_dated(1, 2)),
        )


# The account opened in S-01; a rate written in S-02, a last four re-said
# in S-03 by a READ, and the rate re-said in S-03 too.
THREE_SESSIONS = (
    OPENED_AT_4_25,
    _said("lastFour", LastFour("0471"), "b0rq3"),
    _repriced("3.90", "k3v8n"),
    _said("lastFour", LastFour("0471"), "r0000", session=3, action_type=READ),
    _said(
        "hasInterestRate",
        InterestRate(Decimal("3.90")),
        "r0001",
        session=3,
        action_type=READ,
    ),
)
THREE_DATES = _dates(_dated(1, 2, 3))


def _three_session_twin() -> GraphTwin:
    """The graph twin of the three sessions' log."""

    return graph_twin(fold_trace(THREE_SESSIONS, LOADED_PACK), _dated(1, 2, 3))


@pytest.mark.parametrize(
    ("chosen", "labels"),
    [
        pytest.param([3, 1], ["S-01", "S-03"], id="some, out of order"),
        pytest.param([2], ["S-02"], id="one"),
        pytest.param([1, 2, 3], ["S-01", "S-02", "S-03"], id="every"),
    ],
)
def test_the_lines_for_some_sessions_are_the_full_twins_in_index_order(
    chosen: list[int], labels: list[str]
) -> None:
    twin = _three_session_twin()

    lines = twin.lines_for(chosen)

    assert [json.loads(line)["id"] for line in lines] == labels
    # Byte for byte the full twin's blocks: a scope rewrites none.
    assert set(lines) <= set(twin.lines)


def test_the_lines_for_a_session_not_in_the_twin_are_refused() -> None:
    with pytest.raises(ValueError, match=r"sessions \[4\] are not in"):
        _three_session_twin().lines_for([2, 4])


def test_an_oracle_block_writes_a_node_from_an_earlier_session_in_full() -> (
    None
):
    twin = _three_session_twin()

    oracle = twin.lines_for([3])
    oracle_nodes = read_oracle_text(oracle, LOADED_PACK, THREE_DATES).written
    full_nodes = read_oracle_text(twin.lines, LOADED_PACK, THREE_DATES).written

    # The last four was first written in S-01, outside the chosen sessions,
    # and is written whole all the same.
    assert oracle == (
        '{"id": "S-03", "date": "4 August 2022", "edges": ['
        '{"source": {"id": "b0rq3", "value": "0471"}, "relation": "saidIn",'
        ' "target": {"id": "S-03", "date": "4 August 2022"}},'
        ' {"source": {"id": "k3v8n", "value": "3.90"}, "relation": "saidIn",'
        ' "target": {"id": "S-03", "date": "4 August 2022"}}'
        "]}\n",
    )
    assert oracle_nodes.keys() == {"S-03", "b0rq3", "k3v8n"}
    assert {node: full_nodes[node] for node in oracle_nodes} == oracle_nodes


def test_an_oracle_text_leaves_a_node_from_an_earlier_session_unplaced() -> (
    None
):
    lines = _three_session_twin().lines_for([2, 3])

    reading = read_oracle_text(lines, LOADED_PACK, THREE_DATES)

    # The account and its last four entered in S-01; the S-02 rate's own
    # block is in the text.
    assert reading.occurred_in == {NodeId("k3v8n"): 2}
    assert reading.unplaced == {ACCOUNT, NodeId("b0rq3")}


def test_a_full_twin_read_as_an_oracle_text_places_every_node() -> None:
    lines = _three_session_twin().lines

    reading = read_oracle_text(lines, LOADED_PACK, THREE_DATES)

    assert reading.occurred_in == {
        ACCOUNT: 1,
        NodeId("h2wp4"): 1,
        NodeId("b0rq3"): 1,
        NodeId("k3v8n"): 2,
    }
    assert reading.unplaced == set()
