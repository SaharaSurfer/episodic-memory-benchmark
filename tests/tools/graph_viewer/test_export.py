import datetime
from dataclasses import replace
from decimal import Decimal

import pytest

from mbench.core.records.commands import ReadCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import (
    READ,
    AcceptedCommand,
    Disclosure,
    InitEvent,
    Link,
    Log,
    Record,
    SessionRow,
)
from mbench.core.values.day_offset import DayOffset
from mbench.core.values.protocol import ValueClass
from mbench.packs.spec import (
    Actor,
    EntityType,
    InitAction,
    LoadedPack,
    Source,
    SourceKind,
)
from tests.testpack.values import (
    CardType,
    DepositKind,
    LastFour,
    LifecycleStatus,
    ProductName,
)
from tools.graph_viewer.export import (
    Export,
    ScenarioFacts,
    ValueRow,
    viewer_export,
)

FACTS = ScenarioFacts(pack="viewerpack", seed=7, num_sessions=4, levels=(4, 8))

OPEN = "OPEN_DEPOSIT_ACCOUNT"
ISSUE = "ISSUE_CARD"

# Types and an account's relations are declared out of name order: the export
# lists types and their relations as declared, but values by relation name.
# A card has a status and an account none, so both kinds of type are here.
PAYMENT_CARD = EntityType(
    "PAYMENT_CARD",
    relations={
        "cardType": CardType,
        "lastFour": LastFour,
        "hasStatus": LifecycleStatus,
    },
    status="hasStatus",
    terminal=frozenset({LifecycleStatus("closed")}),
    links={
        "heldIn": frozenset({"DEPOSIT_ACCOUNT"}),
        "billedTo": frozenset({"DEPOSIT_ACCOUNT"}),
    },
    anchor=("cardType", "lastFour"),
)
DEPOSIT_ACCOUNT = EntityType(
    "DEPOSIT_ACCOUNT",
    relations={
        "lastFour": LastFour,
        "kind": DepositKind,
        "maturity": DayOffset,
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
        ISSUE: InitAction(
            ISSUE,
            referent_type=PAYMENT_CARD.name,
            fixes={"hasStatus": LifecycleStatus("active")},
        ),
    },
    actors={"CLIENT": Actor("CLIENT")},
    speakers={},
    sources={
        "operator": Source("operator", SourceKind.DOCUMENT, authority=1),
        "statement": Source("statement", SourceKind.DOCUMENT, authority=1),
    },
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
    value: ValueClass | Link,
    node: str,
) -> Disclosure:
    """A disclosure written by hand: a value node, a mention or a link."""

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


def _linked(
    session: int, entity: NodeId, relation: str, target: NodeId
) -> Disclosure:
    """A card's INIT linking it to an entity, written by hand."""

    # A link makes an edge, not a value node, so its node id goes unused.
    return _said(session, ISSUE, entity, relation, Link(target), "unused")


def _log(*sessions: tuple[Record, ...]) -> Log:
    """A log of one accepted command per session, holding its records."""

    # The export reads the records alone, so any command can carry them.
    return Log().append(
        AcceptedCommand(
            ReadCommand(
                session=records[0].session,
                initiator="CLIENT",
                source="operator",
                entity=CARD,
            ),
            records,
        )
        for records in sessions
    )


def _created(session: int, action_type: str, entity: NodeId) -> InitEvent:
    """An INIT event written by hand, naming only its ActionType."""

    # The export reads only which ActionType created the entity, so the
    # values it wrote are left out.
    return InitEvent(
        session=session,
        initiator="CLIENT",
        action_type=action_type,
        new_id=entity,
        writes={},
    )


OPENED = (
    _said(1, OPEN, ACCOUNT, "kind", DepositKind("checking"), "v0001"),
    _said(1, OPEN, ACCOUNT, "lastFour", LastFour("4471"), "v0002"),
)
ISSUED = (
    _said(2, ISSUE, CARD, "cardType", CardType("debit"), "v0003"),
    _said(2, ISSUE, CARD, "lastFour", LastFour("9012"), "v0004"),
)
HELD_IN = _linked(2, CARD, "heldIn", ACCOUNT)
RENUMBERED = (_said(3, OPEN, ACCOUNT, "lastFour", LastFour("5550"), "v0005"),)
CONTESTED = (
    *RENUMBERED,
    _said(3, OPEN, ACCOUNT, "lastFour", LastFour("1234"), "v0006"),
)
ACTIVE = _said(2, ISSUE, CARD, "hasStatus", LifecycleStatus("active"), "v0008")
# The action type is only the frame: the fold reads the value alone.
CLOSED = _said(3, ISSUE, CARD, "hasStatus", LifecycleStatus("closed"), "v0009")


def _values_of(export: Export, relation: str) -> list[ValueRow]:
    """The export's value rows of the relation, in the export's order."""

    return [v for v in export["values"] if v["relation"] == relation]


def _places(
    export: Export, relation: str
) -> list[tuple[str, int, int, bool, str | None]]:
    """Each value row of the relation's id, place, places, whether it is
    latest and its other half."""

    return [
        (v["id"], v["version"], v["versions"], v["latest"], v["contested"])
        for v in _values_of(export, relation)
    ]


# The frames of the hand-built disclosures, all said by the operator.
OPENED_BY_OPERATOR = {
    "source": "operator",
    "action_type": OPEN,
    "initiator": "CLIENT",
}
ISSUED_BY_OPERATOR = {
    "source": "operator",
    "action_type": ISSUE,
    "initiator": "CLIENT",
}
OPEN_EVENT = _created(1, OPEN, ACCOUNT)
ISSUE_EVENT = _created(2, ISSUE, CARD)


def test_a_small_log_gives_the_exact_export() -> None:
    log = _log(
        (OPEN_EVENT, *OPENED),
        (ISSUE_EVENT, *ISSUED, ACTIVE, HELD_IN),
        (CLOSED,),
    )

    export = viewer_export(log, PACK, FACTS)

    assert export == {
        "schema": "graph-viewer-export/4",
        "meta": {
            "pack": "viewerpack",
            "seed": 7,
            "num_sessions": 4,
            "levels": [4, 8],
        },
        # A hand-built log's rows are never given a tier.
        "sessions": [
            {"index": 1, "tier": None, "tier_name": None, "date": None},
            {"index": 2, "tier": None, "tier_name": None, "date": None},
            {"index": 3, "tier": None, "tier_name": None, "date": None},
        ],
        "entity_types": [
            {
                "name": "PAYMENT_CARD",
                "anchor": ["cardType", "lastFour"],
                "relations": ["cardType", "lastFour", "hasStatus"],
            },
            {
                "name": "DEPOSIT_ACCOUNT",
                "anchor": ["kind", "lastFour"],
                "relations": ["lastFour", "kind", "maturity", "productName"],
            },
        ],
        "entities": [
            {
                "id": "aaaaa",
                "type": "PAYMENT_CARD",
                "session": 2,
                "anchor": {"cardType": "debit", "lastFour": "ending 9012"},
                "label": "debit · ending 9012",
                "status": "closed",
                "terminal": True,
                "init_action": ISSUE,
            },
            {
                "id": "bbbbb",
                "type": "DEPOSIT_ACCOUNT",
                "session": 1,
                "anchor": {"kind": "checking", "lastFour": "ending 4471"},
                "label": "checking · ending 4471",
                "status": None,
                "terminal": None,
                "init_action": OPEN,
            },
        ],
        "values": [
            {
                "id": "v0003",
                "entity": "aaaaa",
                "relation": "cardType",
                "value": "debit",
                "session": 2,
                "version": 1,
                "versions": 1,
                "latest": True,
                "contested": None,
                "said_in": [],
                "value_class": "card_type",
                "anchor_part": True,
                "frame": ISSUED_BY_OPERATOR,
            },
            {
                "id": "v0008",
                "entity": "aaaaa",
                "relation": "hasStatus",
                "value": "active",
                "session": 2,
                "version": 1,
                "versions": 2,
                "latest": False,
                "contested": None,
                "said_in": [],
                "value_class": "lifecycle_status",
                "anchor_part": False,
                "frame": ISSUED_BY_OPERATOR,
            },
            {
                "id": "v0009",
                "entity": "aaaaa",
                "relation": "hasStatus",
                "value": "closed",
                "session": 3,
                "version": 2,
                "versions": 2,
                "latest": True,
                "contested": None,
                "said_in": [],
                "value_class": "lifecycle_status",
                "anchor_part": False,
                "frame": ISSUED_BY_OPERATOR,
            },
            {
                "id": "v0004",
                "entity": "aaaaa",
                "relation": "lastFour",
                "value": "ending 9012",
                "session": 2,
                "version": 1,
                "versions": 1,
                "latest": True,
                "contested": None,
                "said_in": [],
                "value_class": "last_four",
                "anchor_part": True,
                "frame": ISSUED_BY_OPERATOR,
            },
            {
                "id": "v0001",
                "entity": "bbbbb",
                "relation": "kind",
                "value": "checking",
                "session": 1,
                "version": 1,
                "versions": 1,
                "latest": True,
                "contested": None,
                "said_in": [],
                "value_class": "deposit_kind",
                "anchor_part": True,
                "frame": OPENED_BY_OPERATOR,
            },
            {
                "id": "v0002",
                "entity": "bbbbb",
                "relation": "lastFour",
                "value": "ending 4471",
                "session": 1,
                "version": 1,
                "versions": 1,
                "latest": True,
                "contested": None,
                "said_in": [],
                "value_class": "last_four",
                "anchor_part": True,
                "frame": OPENED_BY_OPERATOR,
            },
        ],
        "links": [
            {
                "source": "aaaaa",
                "target": "bbbbb",
                "relation": "heldIn",
                "session": 2,
            },
        ],
        "roles": {},
        "challenge": None,
    }


def test_sessions_are_listed_by_index_with_their_tiers() -> None:
    log = _log(OPENED, (*ISSUED, HELD_IN), RENUMBERED)
    # Built out of index order, so only the export's sort can order them, and
    # tiered but undated, as a backbone's are until challenges solve dates.
    tiered = replace(
        log,
        sessions={
            3: SessionRow(3, tier=0),
            1: SessionRow(1, tier=2),
            2: SessionRow(2, tier=1),
        },
    )

    export = viewer_export(tiered, PACK, FACTS)

    assert export["sessions"] == [
        {"index": 1, "tier": 2, "tier_name": "long", "date": None},
        {"index": 2, "tier": 1, "tier_name": "medium", "date": None},
        {"index": 3, "tier": 0, "tier_name": "short", "date": None},
    ]


def test_a_dated_session_gives_its_date_as_iso() -> None:
    log = _log(OPENED)
    dated = replace(
        log, sessions={1: SessionRow(1, tier=0, date=datetime.date(2025, 3, 1))}
    )

    export = viewer_export(dated, PACK, FACTS)

    (session,) = export["sessions"]
    assert session["date"] == "2025-03-01"


# Sorted after CARD by id, but issued with the account, so its link is older.
OLDER_CARD = NodeId("ccccc")


def test_links_are_listed_by_session_before_source() -> None:
    older_held_in = _linked(1, OLDER_CARD, "heldIn", ACCOUNT)
    log = _log((*OPENED, older_held_in), (*ISSUED, HELD_IN))

    export = viewer_export(log, PACK, FACTS)

    assert [(link["session"], link["source"]) for link in export["links"]] == [
        (1, "ccccc"),
        (2, "aaaaa"),
    ]


def test_one_entitys_links_are_listed_by_relation() -> None:
    # Said out of name order; the fold keeps links in a set, whose order
    # changes from run to run, so only the sort can fix theirs.
    billed_to = _linked(2, CARD, "billedTo", ACCOUNT)
    log = _log(OPENED, (*ISSUED, HELD_IN, billed_to))

    export = viewer_export(log, PACK, FACTS)

    assert [link["relation"] for link in export["links"]] == [
        "billedTo",
        "heldIn",
    ]


def test_a_label_says_the_latest_anchor_value_after_an_update() -> None:
    export = viewer_export(_log(OPENED, RENUMBERED), PACK, FACTS)

    (account,) = export["entities"]
    assert account["anchor"] == {"kind": "checking", "lastFour": "ending 5550"}
    assert account["label"] == "checking · ending 5550"
    # Made in the session that first said it, whatever said it later.
    assert account["session"] == 1


def test_a_contested_anchor_value_says_both_values() -> None:
    export = viewer_export(_log(OPENED, CONTESTED), PACK, FACTS)

    (account,) = export["entities"]
    assert account["label"] == "checking · ending 1234 / ending 5550"


def test_an_anchor_value_never_said_is_left_out_of_the_label() -> None:
    kind_only = (OPENED[0],)

    export = viewer_export(_log(kind_only), PACK, FACTS)

    (account,) = export["entities"]
    assert account["anchor"] == {"kind": "checking"}
    assert account["label"] == "checking"


def test_a_two_version_chain_has_only_its_last_version_latest() -> None:
    export = viewer_export(_log(OPENED, RENUMBERED), PACK, FACTS)

    assert _values_of(export, "lastFour") == [
        {
            "id": "v0002",
            "entity": "bbbbb",
            "relation": "lastFour",
            "value": "ending 4471",
            "session": 1,
            "version": 1,
            "versions": 2,
            "latest": False,
            "contested": None,
            "said_in": [],
            "value_class": "last_four",
            "anchor_part": True,
            "frame": OPENED_BY_OPERATOR,
        },
        {
            "id": "v0005",
            "entity": "bbbbb",
            "relation": "lastFour",
            "value": "ending 5550",
            "session": 3,
            "version": 2,
            "versions": 2,
            "latest": True,
            "contested": None,
            "said_in": [],
            "value_class": "last_four",
            "anchor_part": True,
            "frame": OPENED_BY_OPERATOR,
        },
    ]


def test_a_contested_pairs_two_latest_halves_share_a_place() -> None:
    export = viewer_export(_log(OPENED, CONTESTED), PACK, FACTS)

    # Neither half comes before the other, so the chain has two places; each
    # half names the other.
    assert _places(export, "lastFour") == [
        ("v0002", 1, 2, False, None),
        ("v0005", 2, 2, True, "v0006"),
        ("v0006", 2, 2, True, "v0005"),
    ]


def test_a_pair_contested_from_its_first_write_has_one_place() -> None:
    export = viewer_export(_log(CONTESTED), PACK, FACTS)

    assert _places(export, "lastFour") == [
        ("v0005", 1, 1, True, "v0006"),
        ("v0006", 1, 1, True, "v0005"),
    ]


# Said in a later session than the one that made its entity.
MATURES = _said(3, OPEN, ACCOUNT, "maturity", DayOffset(Decimal(14)), "v0007")


def test_a_date_is_said_from_the_date_of_the_session_that_wrote_it() -> None:
    log = _log(OPENED, (MATURES,))
    dated = replace(
        log,
        sessions={
            1: SessionRow(1, date=datetime.date(2025, 1, 1)),
            3: SessionRow(3, date=datetime.date(2025, 3, 1)),
        },
    )

    export = viewer_export(dated, PACK, FACTS)

    (maturity,) = _values_of(export, "maturity")
    assert maturity["value"] == "15 March 2025"


def test_a_read_marks_said_in_only_on_the_values_it_re_said() -> None:
    # A READ re-says the account's current values, not all of them: the
    # superseded lastFour is not re-said, nor is the kind this READ skips.
    # A re-saying makes no node, so its node id goes unused. Sessions 4 and 9
    # because a set of the two yields 9 first, so only a sort orders them.
    log = _log(
        OPENED,
        RENUMBERED,
        (_said(4, READ, ACCOUNT, "lastFour", LastFour("5550"), "unused"),),
        (_said(9, READ, ACCOUNT, "lastFour", LastFour("5550"), "unused"),),
    )

    export = viewer_export(log, PACK, FACTS)

    said_in = {v["id"]: v["said_in"] for v in export["values"]}
    assert said_in == {"v0001": [], "v0002": [], "v0005": [4, 9]}


@pytest.mark.parametrize(
    ("days", "said"),
    [(14, "+14 days"), (1, "+1 day"), (0, "+0 days"), (-3, "-3 days")],
)
def test_a_date_of_an_undated_session_is_said_as_days_from_it(
    days: int, said: str
) -> None:
    offset = replace(MATURES, value=DayOffset(Decimal(days)))

    export = viewer_export(_log(OPENED, (offset,)), PACK, FACTS)

    (maturity,) = _values_of(export, "maturity")
    assert maturity["value"] == said


def test_a_card_in_a_live_status_is_not_terminal() -> None:
    export = viewer_export(_log((*ISSUED, ACTIVE)), PACK, FACTS)

    (card,) = export["entities"]
    assert (card["status"], card["terminal"]) == ("active", False)


def test_a_contested_status_says_both_and_is_not_terminal() -> None:
    # One session said the card both closed and locked: the fold keeps both
    # as latest, so whether it is terminal can't be read.
    locked = _said(
        3, ISSUE, CARD, "hasStatus", LifecycleStatus("locked"), "v0010"
    )
    log = _log((*ISSUED, ACTIVE), (CLOSED, locked))

    export = viewer_export(log, PACK, FACTS)

    (card,) = export["entities"]
    assert (card["status"], card["terminal"]) == ("closed / locked", None)
    latest = {v["id"]: v["latest"] for v in _values_of(export, "hasStatus")}
    assert latest == {"v0008": False, "v0009": True, "v0010": True}


def test_a_status_never_said_is_null() -> None:
    # The fold takes a card whose INIT skipped the status it fixes.
    export = viewer_export(_log(ISSUED), PACK, FACTS)

    (card,) = export["entities"]
    assert (card["status"], card["terminal"]) == (None, None)


def test_a_frame_is_of_the_disclosure_that_made_the_node() -> None:
    # A later READ by another source re-says the node under its own id, as a
    # generated mention does; it adds a mention, never a frame.
    re_said = Disclosure(
        session=4,
        source="statement",
        action_type=READ,
        initiator="CLIENT",
        entity=ACCOUNT,
        relation="lastFour",
        value=LastFour("5550"),
        node_id=NodeId("v0005"),
    )
    log = _log(OPENED, RENUMBERED, (re_said,))

    export = viewer_export(log, PACK, FACTS)

    (_, renumbered) = _values_of(export, "lastFour")
    assert renumbered["said_in"] == [4]
    assert renumbered["frame"] == OPENED_BY_OPERATOR


def test_an_entity_no_init_event_created_has_no_init_action() -> None:
    # A log of disclosures alone, as most hand-built logs are.
    export = viewer_export(_log(OPENED), PACK, FACTS)

    (account,) = export["entities"]
    assert account["init_action"] is None
