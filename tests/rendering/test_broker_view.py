from datetime import date
from decimal import Decimal

import pytest

from mbench.core.folds.dated_values import DatedValues
from mbench.core.records.commands import ReadCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import (
    READ,
    AcceptedCommand,
    Disclosure,
    Link,
    Log,
    SessionRow,
)
from mbench.core.values.day_offset import DayOffset
from mbench.core.values.protocol import ValueClass
from mbench.core.values.rendering import twin_form
from mbench.packs.finance.values import (
    SAVINGS,
    CounterpartyName,
    LastFour,
    MonetaryAmount,
)
from mbench.packs.spec import LoadedPack, SourceKind
from mbench.rendering.broker_view import (
    DisclosureView,
    EntityView,
    Frame,
    SessionView,
    broker_view,
)
from mbench.startup import Benchmark
from mbench.task_builder import Task
from tests.rendering.built_tasks import PLACES

ACCOUNT = NodeId("acct1")
PAYMENT = NodeId("txn1")

ON_BUILT_TASKS = pytest.mark.parametrize("name", list(PLACES))


def test_a_session_is_its_label_date_and_labelled_disclosures(
    benchmark: Benchmark,
) -> None:
    opened = [
        _said(1, "OPEN_DEPOSIT_ACCOUNT", "customer", "kind", SAVINGS),
        _said(
            1, "OPEN_DEPOSIT_ACCOUNT", "customer", "lastFour", LastFour("4471")
        ),
        _said(
            1,
            "OPEN_DEPOSIT_ACCOUNT",
            "customer",
            "hasMonthlyFee",
            MonetaryAmount(Decimal("5.00")),
        ),
    ]
    later = [
        _said(
            2,
            "CHANGE_ACCOUNT_FEE",
            "letter",
            "hasMonthlyFee",
            MonetaryAmount(Decimal("7.50")),
            initiator="BANK",
        ),
        _said(2, READ, "operator", "lastFour", LastFour("4471")),
    ]
    log = _log({1: date(2024, 6, 20), 2: date(2024, 7, 3)}, opened, later)

    account = EntityView(
        handle="E1",
        type="DEPOSIT_ACCOUNT",
        mention="the savings account ending 4471",
        anchor_parts=("savings", "ending 4471"),
    )
    opening = Frame(
        action_type="OPEN_DEPOSIT_ACCOUNT",
        verb="opened {referent}",
        initiator="CLIENT",
        source="customer",
        source_kind=SourceKind.SPEAKER,
    )
    assert broker_view(log, benchmark.pack) == (
        SessionView(
            label="S-01",
            date="20 June 2024",
            disclosures=(
                DisclosureView(
                    "d1", account, "kind", "savings", None, opening, True
                ),
                DisclosureView(
                    "d2",
                    account,
                    "lastFour",
                    "ending 4471",
                    None,
                    opening,
                    True,
                ),
                DisclosureView(
                    "d3",
                    account,
                    "hasMonthlyFee",
                    "$5.00",
                    None,
                    opening,
                    False,
                ),
            ),
        ),
        SessionView(
            label="S-02",
            date="3 July 2024",
            disclosures=(
                DisclosureView(
                    "d1",
                    account,
                    "hasMonthlyFee",
                    "$7.50",
                    None,
                    Frame(
                        action_type="CHANGE_ACCOUNT_FEE",
                        verb="changed the monthly fee on {referent}",
                        initiator="BANK",
                        source="letter",
                        source_kind=SourceKind.DOCUMENT,
                    ),
                    False,
                ),
                DisclosureView(
                    "d2",
                    account,
                    "lastFour",
                    "ending 4471",
                    None,
                    Frame(
                        action_type=READ,
                        verb=None,
                        initiator="CLIENT",
                        source="operator",
                        source_kind=SourceKind.SPEAKER,
                    ),
                    True,
                ),
            ),
        ),
    )


def test_a_link_names_its_target_and_a_date_counts_from_its_writing_session(
    benchmark: Benchmark,
) -> None:
    opened = [
        _said(1, "OPEN_DEPOSIT_ACCOUNT", "customer", "kind", SAVINGS),
        _said(
            1, "OPEN_DEPOSIT_ACCOUNT", "customer", "lastFour", LastFour("4471")
        ),
    ]
    posted = [
        _said(
            2,
            "POST_TRANSACTION",
            "statement",
            "counterparty",
            CounterpartyName("Adams LLC"),
            entity=PAYMENT,
        ),
        _said(
            2,
            "POST_TRANSACTION",
            "statement",
            "amount",
            MonetaryAmount(Decimal("42.10")),
            entity=PAYMENT,
        ),
        _said(
            2,
            "POST_TRANSACTION",
            "statement",
            "effectiveDate",
            DayOffset(Decimal("-2")),
            entity=PAYMENT,
        ),
        _said(
            2,
            "POST_TRANSACTION",
            "statement",
            "appliesToAccount",
            Link(ACCOUNT),
            entity=PAYMENT,
        ),
    ]
    read = [
        _said(
            3,
            READ,
            "operator",
            "effectiveDate",
            DayOffset(Decimal("-2")),
            entity=PAYMENT,
        ),
    ]
    log = _log(
        {1: date(2024, 6, 20), 2: date(2024, 7, 3), 3: date(2024, 7, 15)},
        opened,
        posted,
        read,
    )

    _, payment, later = broker_view(log, benchmark.pack)

    written, link = payment.disclosures[2:]
    assert written.said == "1 July 2024"
    assert later.disclosures[0].said == "1 July 2024"
    assert link.said is None
    assert link.target == EntityView(
        handle="E1",
        type="DEPOSIT_ACCOUNT",
        mention="the savings account ending 4471",
        anchor_parts=("savings", "ending 4471"),
    )
    assert written.target is None


def test_a_link_to_an_entity_never_named_raises(benchmark: Benchmark) -> None:
    posted = [
        _said(
            1,
            "POST_TRANSACTION",
            "statement",
            "counterparty",
            CounterpartyName("Adams LLC"),
            entity=PAYMENT,
        ),
        _said(
            1,
            "POST_TRANSACTION",
            "statement",
            "amount",
            MonetaryAmount(Decimal("42.10")),
            entity=PAYMENT,
        ),
        _said(
            1,
            "POST_TRANSACTION",
            "statement",
            "appliesToAccount",
            Link(ACCOUNT),
            entity=PAYMENT,
        ),
    ]
    log = _log({1: date(2024, 6, 20)}, posted)

    with pytest.raises(ValueError, match="acct1"):
        broker_view(log, benchmark.pack)


@ON_BUILT_TASKS
def test_labels_run_from_d1_in_the_log_s_order(
    name: str, built: dict[str, Task], benchmark: Benchmark
) -> None:
    log = built[name].challenge.merged_log
    view = broker_view(log, benchmark.pack)

    assert [session.label for session in view] == [
        f"S-{index:02d}" for index in sorted(log.sessions)
    ]
    for index, session in zip(sorted(log.sessions), view, strict=True):
        in_log = [
            (record.relation, record.action_type, record.source)
            for record in log.records
            if isinstance(record, Disclosure) and record.session == index
        ]
        assert [d.label for d in session.disclosures] == [
            f"d{n}" for n in range(1, len(in_log) + 1)
        ]
        assert [
            (d.relation, d.frame.action_type, d.frame.source)
            for d in session.disclosures
        ] == in_log


@ON_BUILT_TASKS
def test_every_mention_is_its_type_s_template_over_its_anchor_parts(
    name: str, built: dict[str, Task], benchmark: Benchmark
) -> None:
    pack = benchmark.pack
    assert pack.wording is not None

    for disclosure in _disclosures(built[name], pack):
        entity = disclosure.entity
        anchor = pack.entity_types[entity.type].anchor
        parts = dict(zip(anchor, entity.anchor_parts, strict=True))
        assert entity.mention == pack.wording.mentions[entity.type].format(
            **parts
        )


@ON_BUILT_TASKS
def test_a_rider_is_a_disclosure_of_an_anchor_part(
    name: str, built: dict[str, Task], benchmark: Benchmark
) -> None:
    pack = benchmark.pack

    for disclosure in _disclosures(built[name], pack):
        anchor = pack.entity_types[disclosure.entity.type].anchor
        assert disclosure.rider == (disclosure.relation in anchor)


@ON_BUILT_TASKS
def test_only_a_read_s_frame_has_no_verb(
    name: str, built: dict[str, Task], benchmark: Benchmark
) -> None:
    for disclosure in _disclosures(built[name], benchmark.pack):
        frame = disclosure.frame
        assert (frame.verb is None) == (frame.action_type == READ)


@ON_BUILT_TASKS
def test_a_link_s_target_is_named_by_its_type_s_template_over_its_anchor(
    name: str, built: dict[str, Task], benchmark: Benchmark
) -> None:
    pack = benchmark.pack
    assert pack.wording is not None
    links = 0

    for record, disclosure in _paired(built[name], pack):
        target = disclosure.target
        if not isinstance(record.value, Link):
            assert target is None
            continue

        links += 1
        assert target is not None
        assert disclosure.said is None
        anchor = pack.entity_types[target.type].anchor
        parts = dict(zip(anchor, target.anchor_parts, strict=True))
        assert target.mention == pack.wording.mentions[target.type].format(
            **parts
        )

    assert links > 0


@ON_BUILT_TASKS
def test_a_date_is_said_as_the_graph_twin_writes_it_in_every_session(
    name: str, built: dict[str, Task], benchmark: Benchmark
) -> None:
    challenge = built[name].challenge
    graph = challenge.g_noisy
    dated = DatedValues(graph, challenge.merged_log.sessions)
    dates = 0

    for record, disclosure in _paired(built[name], benchmark.pack):
        if not isinstance(record.value, DayOffset):
            continue

        dates += 1
        # A date is written once, so its pair holds the one node every
        # later READ re-says.
        (node,) = graph.latest((record.entity, record.relation))
        assert disclosure.said == twin_form(dated.value(node.id))

    assert dates > 0


def _disclosures(task: Task, pack: LoadedPack) -> list[DisclosureView]:
    """Every disclosure of the task's view, session by session."""

    return [
        disclosure
        for session in broker_view(task.challenge.merged_log, pack)
        for disclosure in session.disclosures
    ]


def _paired(
    task: Task, pack: LoadedPack
) -> list[tuple[Disclosure, DisclosureView]]:
    """Every disclosure of the task's log beside its view, in order."""

    log = task.challenge.merged_log
    records = [
        record
        for index in sorted(log.sessions)
        for record in log.records
        if isinstance(record, Disclosure) and record.session == index
    ]

    return list(zip(records, _disclosures(task, pack), strict=True))


def _said(
    session: int,
    action_type: str,
    source: str,
    relation: str,
    value: ValueClass | Link,
    *,
    initiator: str = "CLIENT",
    entity: NodeId = ACCOUNT,
) -> Disclosure:
    """A disclosure, about the account unless told, written by hand."""

    return Disclosure(
        session=session,
        source=source,
        action_type=action_type,
        initiator=initiator,
        entity=entity,
        relation=relation,
        value=value,
        node_id=NodeId(f"v{session}{entity}{relation}"),
    )


def _log(dates: dict[int, date], *sessions: list[Disclosure]) -> Log:
    """A log of one accepted command per session, with its dates."""

    # The view reads the records alone, so any command can carry them.
    commands = [
        AcceptedCommand(
            ReadCommand(
                session=records[0].session,
                initiator="CLIENT",
                source="operator",
                entity=records[0].entity,
            ),
            tuple(records),
        )
        for records in sessions
    ]

    return Log(
        tuple(commands),
        {index: SessionRow(index, date=day) for index, day in dates.items()},
    )
