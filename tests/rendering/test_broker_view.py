from datetime import date
from decimal import Decimal

import pytest

from mbench.core.records.commands import ReadCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import (
    READ,
    AcceptedCommand,
    Disclosure,
    Log,
    SessionRow,
)
from mbench.core.values.protocol import ValueClass
from mbench.packs.finance.values import SAVINGS, LastFour, MonetaryAmount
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
                DisclosureView("d1", account, "kind", "savings", opening, True),
                DisclosureView(
                    "d2", account, "lastFour", "ending 4471", opening, True
                ),
                DisclosureView(
                    "d3", account, "hasMonthlyFee", "$5.00", opening, False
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


def _disclosures(task: Task, pack: LoadedPack) -> list[DisclosureView]:
    """Every disclosure of the task's view, session by session."""

    return [
        disclosure
        for session in broker_view(task.challenge.merged_log, pack)
        for disclosure in session.disclosures
    ]


def _said(
    session: int,
    action_type: str,
    source: str,
    relation: str,
    value: ValueClass,
    *,
    initiator: str = "CLIENT",
) -> Disclosure:
    """A disclosure about the account, written by hand."""

    return Disclosure(
        session=session,
        source=source,
        action_type=action_type,
        initiator=initiator,
        entity=ACCOUNT,
        relation=relation,
        value=value,
        node_id=NodeId(f"v{session}{relation}"),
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
                entity=ACCOUNT,
            ),
            tuple(records),
        )
        for records in sessions
    ]

    return Log(
        tuple(commands),
        {index: SessionRow(index, date=day) for index, day in dates.items()},
    )
