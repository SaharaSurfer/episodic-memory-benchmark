import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from functools import cache
from itertools import chain
from typing import ClassVar, Self

from mbench.core.values.protocol import (
    PackValueClass,
    UniquenessScope,
    Zone,
    ZonedValueClass,
)
from mbench.packs.finance.counterparties import COUNTERPARTY_LISTS
from mbench.packs.finance.names import normalised

_CENT = Decimal("0.01")
_FOUR_DIGITS = re.compile(r"[0-9]{4}")
_FIVE_DIGITS = re.compile(r"[0-9]{5}")

# Generic names many banks use, so none points to one bank or its prices.
# No name is in both deposit lists, so a name never belongs to two kinds.
CHECKING_PRODUCTS = (
    "Everyday Checking",
    "Premier Checking",
    "Student Checking",
    "Basic Checking",
)
SAVINGS_PRODUCTS = (
    "High Yield Savings",
    "Everyday Savings",
    "Goal Saver",
    "Money Market Savings",
)
CARD_PRODUCTS = (
    "Cash Back Card",
    "Travel Rewards Card",
    "Platinum Card",
    "Low Rate Card",
    "Secured Card",
)
# The product pools by name, so readers never list the pools themselves.
PRODUCT_LISTS: Mapping[str, tuple[str, ...]] = {
    "checking_products": CHECKING_PRODUCTS,
    "savings_products": SAVINGS_PRODUCTS,
    "card_products": CARD_PRODUCTS,
}

# English ordinal suffixes by last digit. The teens all take "th".
_ORDINAL_SUFFIXES = {1: "st", 2: "nd", 3: "rd"}


def _two_places(payload: Decimal) -> Decimal:
    """The payload held to two places, if it fits in two, else as given."""

    if not (isinstance(payload, Decimal) and payload.is_finite()):
        return payload

    try:
        held = payload.quantize(_CENT)
    except InvalidOperation:
        # Too many digits to hold two places, validation refuses it.
        return payload

    # Only an exact fit is rescaled, so a more precise value stays
    # invalid instead of being rounded into a valid one.
    if held != payload:
        return payload

    return held.copy_abs() if held.is_zero() else held


@dataclass(frozen=True)
class _TwoPlaceDecimal(PackValueClass):
    """A decimal stored to exactly two places, so 26.4 and 26.40 are one."""

    payload: Decimal

    def __post_init__(self) -> None:
        """Store the payload to two places where it fits in two."""

        object.__setattr__(self, "payload", _two_places(self.payload))

    def _holds_two_places(self) -> bool:
        """Whether the payload is a finite decimal with exactly two places."""

        return (
            isinstance(self.payload, Decimal)
            and self.payload.is_finite()
            and self.payload.as_tuple().exponent == -2
        )


@dataclass(frozen=True)
class MonetaryAmount(_TwoPlaceDecimal):
    """Dollars and cents, never negative."""

    tag: ClassVar[str] = "monetary_amount"

    def is_valid(self) -> bool:
        """A two-place decimal of at least zero."""

        return self._holds_two_places() and self.payload >= 0

    def render(self) -> str:
        """Dollars with thousands separators, as "$1,234.56"."""

        return f"${self.payload:,}"


@dataclass(frozen=True)
class InterestRate(_TwoPlaceDecimal):
    """A percentage under 100 points."""

    tag: ClassVar[str] = "interest_rate"

    def is_valid(self) -> bool:
        """A two-place decimal from 0 up to, not including, 100."""

        return self._holds_two_places() and 0 <= self.payload < 100

    def render(self) -> str:
        """The percentage, as "4.25%"."""

        return f"{self.payload}%"


@dataclass(frozen=True)
class DayOfMonth(PackValueClass):
    """
    A day of the month a payment falls due.

    It stops at 28, so every month has the day. Built from a decimal so a
    range can draw it; equality is the number's, so 15 and 15.0 are one day.
    """

    tag: ClassVar[str] = "day_of_month"

    payload: Decimal

    def is_valid(self) -> bool:
        """A whole number from 1 to 28."""

        return (
            isinstance(self.payload, Decimal)
            and self.payload.is_finite()
            and self.payload == self.payload.to_integral_value()
            and 1 <= self.payload <= 28
        )

    def render(self) -> str:
        """The day as an English ordinal: "the 1st", "the 22nd"."""

        day = int(self.payload)
        suffix = (
            "th" if 11 <= day <= 13 else _ORDINAL_SUFFIXES.get(day % 10, "th")
        )

        return f"the {day}{suffix}"


@dataclass(frozen=True)
class _DigitString(ZonedValueClass, PackValueClass):
    """A fixed number of digits, whose lookalikes are one slip away."""

    DIGITS: ClassVar[re.Pattern[str]]
    payload: str

    def is_valid(self) -> bool:
        """Exactly the class's number of ASCII digits."""

        return self.DIGITS.fullmatch(self.payload) is not None

    def zone(self, other: Self) -> Zone:
        """Same if equal, near if a lookalike, far otherwise."""

        if other == self:
            return Zone.SAME

        if other.payload in _digit_lookalikes(self.payload):
            return Zone.NEAR

        return Zone.FAR

    def near(self) -> Iterator[Self]:
        """Every lookalike of these digits."""

        for payload in sorted(_digit_lookalikes(self.payload)):
            yield type(self)(payload)


@dataclass(frozen=True)
class LastFour(_DigitString):
    """The last four digits of an account or card number."""

    tag: ClassVar[str] = "last_four"
    scope: ClassVar[UniquenessScope] = UniquenessScope.SCENARIO
    DIGITS: ClassVar[re.Pattern[str]] = _FOUR_DIGITS

    def render(self) -> str:
        """As the dialogue says it: "ending 4471"."""

        return f"ending {self.payload}"


@dataclass(frozen=True)
class ReferenceNumber(_DigitString):
    """The five-digit number a service case goes by."""

    tag: ClassVar[str] = "reference_number"
    scope: ClassVar[UniquenessScope] = UniquenessScope.TYPE
    DIGITS: ClassVar[re.Pattern[str]] = _FIVE_DIGITS

    def render(self) -> str:
        """As the dialogue says it: "case 48213"."""

        return f"case {self.payload}"


# Kept per string: an anchor is compared with every one its type holds.
@cache
def _digit_lookalikes(digits: str) -> frozenset[str]:
    """Strings with one digit changed or two neighbours swapped."""

    lookalikes: set[str] = set()

    for i, digit in enumerate(digits):
        for other in "0123456789":
            if other != digit:
                lookalikes.add(digits[:i] + other + digits[i + 1 :])

    for i in range(len(digits) - 1):
        swapped = digits[:i] + digits[i + 1] + digits[i] + digits[i + 2 :]
        if swapped != digits:
            lookalikes.add(swapped)

    return frozenset(lookalikes)


@dataclass(frozen=True)
class _Member(PackValueClass):
    """One member of a fixed list, spelled exactly as listed."""

    MEMBERS: ClassVar[frozenset[str]]
    payload: str

    def is_valid(self) -> bool:
        """One of the listed members."""

        return self.payload in self.MEMBERS

    def render(self) -> str:
        """The member as words: "under review"."""

        return self.payload.replace("_", " ")


@dataclass(frozen=True)
class ProductName(_Member):
    """The name of an account's product, from the pack's product lists."""

    tag: ClassVar[str] = "product_name"
    MEMBERS: ClassVar[frozenset[str]] = frozenset(
        chain.from_iterable(PRODUCT_LISTS.values())
    )

    def render(self) -> str:
        """The name as spelled."""

        return self.payload


@dataclass(frozen=True)
class CounterpartyName(_Member):
    """
    Who the other side of a transaction is, from the counterparty lists.

    Two names are one counterparty if they match once case, punctuation
    and spaces are ignored, so "chang fisher" is "Chang-Fisher". A name is
    still valid and said only as the list spells it.
    """

    tag: ClassVar[str] = "counterparty_name"
    MEMBERS: ClassVar[frozenset[str]] = frozenset(
        chain.from_iterable(COUNTERPARTY_LISTS.values())
    )

    def __eq__(self, other: object) -> bool:
        """Equal to a counterparty name with the same normalised spelling."""

        if type(other) is not type(self):
            return NotImplemented

        return normalised(self.payload) == normalised(other.payload)

    def __hash__(self) -> int:
        """The hash of the normalised spelling, as equality compares."""

        return hash(normalised(self.payload))

    def render(self) -> str:
        """The name as spelled."""

        return self.payload


def _seal(cls: type[_Member], namespace: Mapping[str, object]) -> None:
    """Set the class's members to the payloads of its constants."""

    # Members set in the class body, or a second seal, would list them twice.
    if "MEMBERS" in vars(cls):
        raise TypeError(f"{cls.__name__} already has its members")

    # Exactly the class: a subclass's constants are not its members.
    members = frozenset(
        value.payload for value in namespace.values() if type(value) is cls
    )
    if not members:
        raise ValueError(f"{cls.__name__} has no constants to seal")

    cls.MEMBERS = members


@dataclass(frozen=True)
class LifecycleStatus(_Member):
    """
    Where an entity is in its life. Every type's statuses are here.

    Members are the constants that follow.
    """

    tag: ClassVar[str] = "lifecycle_status"


ACTIVE = LifecycleStatus("active")
FROZEN = LifecycleStatus("frozen")
CLOSED = LifecycleStatus("closed")
INACTIVE = LifecycleStatus("inactive")
LOCKED = LifecycleStatus("locked")
SCHEDULED = LifecycleStatus("scheduled")
PENDING = LifecycleStatus("pending")
POSTED = LifecycleStatus("posted")
REVERSED = LifecycleStatus("reversed")
CANCELLED = LifecycleStatus("cancelled")
OPEN = LifecycleStatus("open")
UNDER_REVIEW = LifecycleStatus("under_review")
APPROVED = LifecycleStatus("approved")
DENIED = LifecycleStatus("denied")
_seal(LifecycleStatus, vars())


@dataclass(frozen=True)
class _Classification(ZonedValueClass, _Member):
    """One of a short list of kinds, none of which looks like another."""

    # Kinds whose words are not just the member with spaces for underscores.
    SAID_AS: ClassVar[Mapping["_Classification", str]] = {}

    def render(self) -> str:
        """The kind as words: "fraud report", "bill payment"."""

        return self.SAID_AS.get(self) or super().render()

    def zone(self, other: Self) -> Zone:
        """Same if equal, far otherwise: no kind looks like another."""

        return Zone.SAME if other == self else Zone.FAR

    def near(self) -> Iterator[Self]:
        """Nothing: the near zone is empty."""

        yield from ()


@dataclass(frozen=True)
class DepositKind(_Classification):
    """
    Whether a deposit account is checking or savings.

    Members are the constants that follow.
    """

    tag: ClassVar[str] = "deposit_kind"


CHECKING = DepositKind("checking")
SAVINGS = DepositKind("savings")
_seal(DepositKind, vars())


@dataclass(frozen=True)
class CardType(_Classification):
    """
    Whether a payment card is a credit or a debit card.

    Members are the constants that follow.
    """

    tag: ClassVar[str] = "card_type"


CREDIT = CardType("credit")
DEBIT = CardType("debit")
_seal(CardType, vars())


@dataclass(frozen=True)
class TransactionKind(_Classification):
    """
    How money moved in a transaction.

    Members are the constants that follow.
    """

    tag: ClassVar[str] = "transaction_kind"


PURCHASE = TransactionKind("purchase")
DEPOSIT = TransactionKind("deposit")
P2P = TransactionKind("p2p")
WIRE = TransactionKind("wire")
BILL_PAY = TransactionKind("bill_pay")
_seal(TransactionKind, vars())
TransactionKind.SAID_AS = {P2P: "p2p transfer", BILL_PAY: "bill payment"}


@dataclass(frozen=True)
class CaseKind(_Classification):
    """
    What a service case is opened for.

    Members are the constants that follow.
    """

    tag: ClassVar[str] = "case_kind"


DISPUTE = CaseKind("dispute")
FRAUD_REPORT = CaseKind("fraud_report")
CARD_REQUEST = CaseKind("card_request")
_seal(CaseKind, vars())
