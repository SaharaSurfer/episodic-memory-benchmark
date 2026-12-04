from datetime import date
from decimal import Decimal

import pytest

from mbench.core.folds.dated_values import DatedValues
from mbench.core.folds.graph import Graph, fold_trace
from mbench.core.records.ids import NodeId
from mbench.core.records.log import SessionRow
from mbench.core.values.calendar_date import CalendarDate
from mbench.core.values.day_offset import DayOffset
from mbench.core.values.protocol import ValueClass
from tests.core.records.handmade import (
    OPEN_ACCOUNT,
    disclosure_of,
    opened_event,
)
from tests.testpack.pack import LOADED_PACK
from tests.testpack.values import LastFour

ACCOUNT = NodeId("aaaaa")
NODE = NodeId("bbbbb")


def _said_in_one_then_three(value: ValueClass) -> Graph:
    # Written by the opening in session 1, then re-said by a READ in 3.
    return fold_trace(
        (
            opened_event(ACCOUNT, {"lastFour": value}),
            disclosure_of(
                ACCOUNT,
                "lastFour",
                value,
                session=1,
                action_type=OPEN_ACCOUNT,
                node_id=NODE,
            ),
            disclosure_of(ACCOUNT, "lastFour", value, session=3),
        ),
        LOADED_PACK,
    )


def test_an_offset_reads_as_its_creating_sessions_day_though_re_said() -> None:
    graph = _said_in_one_then_three(DayOffset(Decimal(-3)))
    sessions = {
        1: SessionRow(1, date=date(2026, 3, 3)),
        3: SessionRow(3, date=date(2026, 5, 20)),
    }

    value = DatedValues(graph, sessions).value(NODE)

    assert graph.mentions(NODE) == {3}
    assert value == CalendarDate(date(2026, 2, 28))


def test_any_other_value_reads_as_the_node_holds_it() -> None:
    held = LastFour("4471")
    graph = _said_in_one_then_three(held)
    sessions = {1: SessionRow(1, date=date(2026, 3, 3)), 3: SessionRow(3)}

    assert DatedValues(graph, sessions).value(NODE) is held


def test_an_offset_whose_creating_session_is_undated_is_refused() -> None:
    graph = _said_in_one_then_three(DayOffset(Decimal(2)))
    sessions = {
        1: SessionRow(1),
        3: SessionRow(3, date=date(2026, 5, 20)),
    }

    with pytest.raises(ValueError, match="session 1 has no date"):
        DatedValues(graph, sessions).value(NODE)
