from mbench.core.records.commands import ReadCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import AcceptedCommand, Disclosure, Log
from mbench.core.values.protocol import ValueClass
from mbench.packs.spec import (
    Actor,
    EntityType,
    InitAction,
    LoadedPack,
    Source,
    SourceKind,
)
from tests.testpack.values import CardType, DepositKind, LastFour, ProductName
from tools.graph_viewer.export import ScenarioFacts, viewer_export

FACTS = ScenarioFacts(pack="viewerpack", seed=7, num_sessions=4, levels=(4, 8))

OPEN = "OPEN_DEPOSIT_ACCOUNT"
ISSUE = "ISSUE_CARD"

# Declared out of name order, so the export is seen to keep the pack's order.
PAYMENT_CARD = EntityType(
    "PAYMENT_CARD",
    relations={"cardType": CardType, "lastFour": LastFour},
    anchor=("cardType", "lastFour"),
)
DEPOSIT_ACCOUNT = EntityType(
    "DEPOSIT_ACCOUNT",
    relations={
        "kind": DepositKind,
        "lastFour": LastFour,
        "productName": ProductName,
    },
    anchor=("kind", "lastFour"),
)

# A pack of the viewer tests' own, so the expected export lists only what
# these tests declare.
PACK = LoadedPack(
    entity_types={
        PAYMENT_CARD.name: PAYMENT_CARD,
        DEPOSIT_ACCOUNT.name: DEPOSIT_ACCOUNT,
    },
    action_types={
        OPEN: InitAction(OPEN, referent_type=DEPOSIT_ACCOUNT.name),
        ISSUE: InitAction(ISSUE, referent_type=PAYMENT_CARD.name),
    },
    actors={"CLIENT": Actor("CLIENT")},
    speakers={},
    sources={"operator": Source("operator", SourceKind.DOCUMENT, authority=1)},
    owner="CLIENT",
)

# Created second, sorted first: the export lists entities by id.
CARD = NodeId("aaaaa")
ACCOUNT = NodeId("bbbbb")


def _said(
    session: int,
    action_type: str,
    entity: NodeId,
    relation: str,
    value: ValueClass,
    node: str,
) -> Disclosure:
    """A disclosure written by hand, creating or re-saying a value node."""

    return Disclosure(
        session=session,
        source="operator",
        action_type=action_type,
        initiator="CLIENT",
        entity=entity,
        relation=relation,
        value=value,
        node_id=NodeId(node),
    )


def _log(*sessions: tuple[Disclosure, ...]) -> Log:
    """A log of one accepted command per session, holding its disclosures."""

    # The export folds the records alone, so any command can carry them.
    return Log().append(
        AcceptedCommand(
            ReadCommand(
                session=records[0].session,
                initiator="CLIENT",
                source="operator",
                entity=records[0].entity,
            ),
            records,
        )
        for records in sessions
    )


OPENED = (
    _said(1, OPEN, ACCOUNT, "kind", DepositKind("checking"), "v0001"),
    _said(1, OPEN, ACCOUNT, "lastFour", LastFour("4471"), "v0002"),
)
ISSUED = (
    _said(2, ISSUE, CARD, "cardType", CardType("debit"), "v0003"),
    _said(2, ISSUE, CARD, "lastFour", LastFour("9012"), "v0004"),
)


def test_a_small_log_gives_the_exact_export() -> None:
    export = viewer_export(_log(OPENED, ISSUED), PACK, FACTS)

    assert export == {
        "schema": "graph-viewer-export/1",
        "meta": {
            "pack": "viewerpack",
            "seed": 7,
            "num_sessions": 4,
            "levels": [4, 8],
        },
        "entity_types": [
            {
                "name": "PAYMENT_CARD",
                "anchor": ["cardType", "lastFour"],
                "relations": ["cardType", "lastFour"],
            },
            {
                "name": "DEPOSIT_ACCOUNT",
                "anchor": ["kind", "lastFour"],
                "relations": ["kind", "lastFour", "productName"],
            },
        ],
        "entities": [
            {
                "id": "aaaaa",
                "type": "PAYMENT_CARD",
                "session": 2,
                "anchor": {"cardType": "debit", "lastFour": "ending 9012"},
                "label": "debit · ending 9012",
            },
            {
                "id": "bbbbb",
                "type": "DEPOSIT_ACCOUNT",
                "session": 1,
                "anchor": {"kind": "checking", "lastFour": "ending 4471"},
                "label": "checking · ending 4471",
            },
        ],
        "roles": {},
    }


def test_a_label_says_the_latest_anchor_value_after_an_update() -> None:
    renumbered = _said(3, OPEN, ACCOUNT, "lastFour", LastFour("5550"), "v0005")

    export = viewer_export(_log(OPENED, (renumbered,)), PACK, FACTS)

    (account,) = export["entities"]
    assert account["anchor"] == {"kind": "checking", "lastFour": "ending 5550"}
    assert account["label"] == "checking · ending 5550"
    # Made in the session that first said it, whatever said it later.
    assert account["session"] == 1


def test_a_contested_anchor_value_says_both_values() -> None:
    contested = (
        _said(3, OPEN, ACCOUNT, "lastFour", LastFour("5550"), "v0005"),
        _said(3, OPEN, ACCOUNT, "lastFour", LastFour("1234"), "v0006"),
    )

    export = viewer_export(_log(OPENED, contested), PACK, FACTS)

    (account,) = export["entities"]
    assert account["label"] == "checking · ending 1234 / ending 5550"


def test_an_anchor_value_never_said_is_left_out_of_the_label() -> None:
    kind_only = (OPENED[0],)

    export = viewer_export(_log(kind_only), PACK, FACTS)

    (account,) = export["entities"]
    assert account["anchor"] == {"kind": "checking"}
    assert account["label"] == "checking"
