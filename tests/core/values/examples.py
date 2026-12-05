import json
from datetime import date
from decimal import Decimal

from mbench.core.values.calendar_date import CalendarDate
from mbench.core.values.day_offset import DayOffset
from mbench.core.values.protocol import ValueClass
from mbench.core.values.rendering import stored_as_number, twin_form
from mbench.packs.finance import values as finance
from tests.testpack import values as testpack
from tests.valuegate.pack import WickLength

# One valid value of every class each pack's relations use, and of the
# core's `DayOffset` and `CalendarDate`, the classes its loaded pack gives by
# tag, so a test over every class covers each whether or not a built task
# reaches it.
FINANCE_VALUES = (
    finance.CardType("debit"),
    finance.CaseKind("dispute"),
    finance.CounterpartyName("Adams LLC"),
    finance.DayOfMonth(Decimal("15")),
    finance.DepositKind("savings"),
    finance.InterestRate(Decimal("4.20")),
    finance.LastFour("0042"),
    finance.LifecycleStatus("active"),
    finance.MonetaryAmount(Decimal("1200.50")),
    finance.ProductName("Basic Checking"),
    finance.ReferenceNumber("04213"),
    finance.TransactionKind("p2p"),
    DayOffset(Decimal("-3")),
    CalendarDate(date(2022, 8, 4)),
)
TEST_PACK_VALUES = (
    testpack.CardType("credit"),
    testpack.CaseKind("fraud_report"),
    testpack.DepositKind("checking"),
    testpack.InterestRate(Decimal("0.10")),
    testpack.LastFour("0007"),
    testpack.LifecycleStatus("cancelled"),
    testpack.MonetaryAmount(Decimal("30.00")),
    testpack.ProductName("Everyday Savings"),
    testpack.ReferenceNumber("00213"),
    DayOffset(Decimal("12")),
    CalendarDate(date(2024, 2, 29)),
)
VALUE_GATE_VALUES = (
    WickLength("short"),
    DayOffset(Decimal("0")),
    CalendarDate(date(2026, 1, 1)),
)


def answer_form(value: ValueClass) -> str:
    """One value as the twin writes it in an answer: a number, else a string."""

    # A decimal payload is a JSON number, written with its trailing zeros.
    if stored_as_number(type(value)):
        return twin_form(value)

    return json.dumps(twin_form(value))
