import json
from collections.abc import Mapping
from datetime import date
from decimal import Decimal

import pytest

from mbench.core.folds.graph import fold_trace
from mbench.core.records.ids import NodeId
from mbench.core.records.log import READ, Disclosure, Link, SessionRow
from mbench.core.values.protocol import ValueClass
from mbench.packs.finance import values as finance
from mbench.packs.spec import LoadedPack
from mbench.rendering.graph_twin import graph_twin
from tests.core.records.handmade import OPEN_ACCOUNT, disclosure_of
from tests.packs.finance.shapes import load_finance
from tests.testpack.pack import LOADED_PACK
from tests.testpack.values import (
    INACTIVE,
    DepositKind,
    InterestRate,
    LastFour,
    ProductName,
)

ACCOUNT = NodeId("q81zk")
OTHER_ACCOUNT = NodeId("w3bn8")
CARD = NodeId("7c0kx")

DATES = {
    1: date(2022, 7, 4),
    2: date(2022, 7, 15),
    3: date(2022, 8, 4),
    8: date(2022, 7, 15),
    10: date(2022, 8, 4),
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
    graph = fold_trace(disclosures, pack)

    return graph_twin(graph, sessions).lines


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
