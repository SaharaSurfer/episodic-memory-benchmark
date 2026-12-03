from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import pytest

from mbench.core.values.calendar_date import CalendarDate
from mbench.core.values.day_offset import DayOffset
from mbench.core.values.protocol import UniquenessScope, ValueClass
from mbench.core.values.samplers import Range
from mbench.packs.finance import values
from mbench.packs.finance.counterparties import (
    BILLERS,
    MERCHANTS,
    PAYERS,
    RECIPIENTS,
)
from mbench.packs.finance.pools import POOLS
from mbench.packs.finance.values import (
    CARD_PRODUCTS,
    CHECKING_PRODUCTS,
    SAVINGS_PRODUCTS,
    CardType,
    CaseKind,
    CounterpartyName,
    DayOfMonth,
    DepositKind,
    InterestRate,
    LastFour,
    LifecycleStatus,
    MonetaryAmount,
    ProductName,
    ReferenceNumber,
    TransactionKind,
    _Member,
    _seal,
)
from mbench.packs.spec import LoadedPack
from tests.value_class_contract import (
    ClassCase,
    ContractCheck,
    checks_for,
)

# A float sneaks past the type checker only through Any.
FLOAT: Any = 26.4


def _amount(text: str) -> MonetaryAmount:
    return MonetaryAmount(Decimal(text))


def _rate(text: str) -> InterestRate:
    return InterestRate(Decimal(text))


def _day(text: str) -> DayOfMonth:
    return DayOfMonth(Decimal(text))


CASES: list[ClassCase[Any]] = [
    ClassCase(
        MonetaryAmount,
        valid=[
            _amount("0"),
            _amount("5"),
            _amount("12.5"),
            _amount("1234.56"),
            _amount("15000"),
        ],
        # The invalid lists hold the ticket's refusals: a negative or
        # three-place amount, a rate of 100, day 29, a name in no list.
        invalid=[
            _amount("1234.567"),
            _amount("-5"),
            _amount("-0.01"),
            _amount("Infinity"),
            _amount("NaN"),
            _amount("1E+40"),
            MonetaryAmount(FLOAT),
        ],
        equal_pairs=[
            (_amount("5"), _amount("5.00")),
            (_amount("-0"), _amount("0")),
            (_amount("12.500"), _amount("12.5")),
        ],
    ),
    ClassCase(
        InterestRate,
        valid=[_rate("0"), _rate("0.01"), _rate("4.25"), _rate("99.99")],
        invalid=[
            _rate("4.255"),
            _rate("-0.01"),
            _rate("100"),
            _rate("NaN"),
            InterestRate(FLOAT),
        ],
        equal_pairs=[
            (_rate("26.4"), _rate("26.40")),
            (_rate("0"), _rate("0.00")),
        ],
    ),
    ClassCase(
        LifecycleStatus,
        valid=[
            LifecycleStatus(s)
            for s in [
                "active",
                "frozen",
                "closed",
                "inactive",
                "locked",
                "scheduled",
                "pending",
                "posted",
                "reversed",
                "cancelled",
                "open",
                "under_review",
                "approved",
                "denied",
            ]
        ],
        invalid=[
            LifecycleStatus("under review"),
            LifecycleStatus("Active"),
            LifecycleStatus(""),
        ],
    ),
    ClassCase(
        LastFour,
        valid=[LastFour("4471"), LastFour("0000"), LastFour("4417")],
        invalid=[
            LastFour("447"),
            LastFour("44711"),
            LastFour("44a1"),
            LastFour("４４７１"),
        ],
        near_pairs=[
            (LastFour("4471"), LastFour("4472")),
            (LastFour("4471"), LastFour("9471")),
            (LastFour("4471"), LastFour("4417")),
            (LastFour("1234"), LastFour("2134")),
        ],
        far_pairs=[
            (LastFour("4471"), LastFour("4482")),
            (LastFour("1234"), LastFour("4231")),
            (LastFour("1234"), LastFour("1342")),
        ],
    ),
    ClassCase(
        ReferenceNumber,
        valid=[
            ReferenceNumber("48213"),
            ReferenceNumber("00000"),
            ReferenceNumber("48231"),
        ],
        invalid=[
            ReferenceNumber("4821"),
            ReferenceNumber("482130"),
            ReferenceNumber("48a13"),
            ReferenceNumber("４８２１３"),
        ],
        near_pairs=[
            (ReferenceNumber("48213"), ReferenceNumber("48214")),
            (ReferenceNumber("48213"), ReferenceNumber("98213")),
            (ReferenceNumber("48213"), ReferenceNumber("48231")),
        ],
        far_pairs=[
            (ReferenceNumber("48213"), ReferenceNumber("48320")),
            (ReferenceNumber("12345"), ReferenceNumber("54321")),
        ],
    ),
    ClassCase(
        ProductName,
        valid=[
            ProductName(name)
            for name in [*CHECKING_PRODUCTS, *SAVINGS_PRODUCTS, *CARD_PRODUCTS]
        ],
        invalid=[
            ProductName(CHECKING_PRODUCTS[0].lower()),
            ProductName(f" {CHECKING_PRODUCTS[0]}"),
            ProductName("Gold Checking Plus"),
            ProductName(""),
        ],
    ),
    # Equal pairs across spellings would fail the check that equal values
    # render alike: a name renders as the pool spells it. Every member is
    # listed, so the check that valid values are distinct also checks that
    # no two members, in one pool or two, are one counterparty.
    ClassCase(
        CounterpartyName,
        valid=[
            CounterpartyName(name)
            for name in [*MERCHANTS, *PAYERS, *BILLERS, *RECIPIENTS]
        ],
        invalid=[
            CounterpartyName(MERCHANTS[0].lower()),
            CounterpartyName(f" {MERCHANTS[0]}"),
            CounterpartyName("Netflix"),
            CounterpartyName(""),
        ],
    ),
    ClassCase(
        DayOfMonth,
        valid=[_day(str(day)) for day in range(1, 29)],
        invalid=[
            _day("0"),
            _day("29"),
            _day("31"),
            _day("-1"),
            _day("1.5"),
            _day("NaN"),
            _day("Infinity"),
            DayOfMonth(FLOAT),
        ],
        equal_pairs=[(_day("15"), _day("15.0")), (_day("1E+1"), _day("10"))],
    ),
    ClassCase(
        DepositKind,
        valid=[DepositKind("checking"), DepositKind("savings")],
        invalid=[DepositKind("credit"), DepositKind("Checking")],
        far_pairs=[(DepositKind("checking"), DepositKind("savings"))],
    ),
    ClassCase(
        CardType,
        valid=[CardType("credit"), CardType("debit")],
        invalid=[CardType("checking"), CardType("Debit")],
        far_pairs=[(CardType("credit"), CardType("debit"))],
    ),
    ClassCase(
        TransactionKind,
        valid=[
            TransactionKind(k)
            for k in ["purchase", "deposit", "p2p", "wire", "bill_pay"]
        ],
        invalid=[TransactionKind("bill payment"), TransactionKind("P2P")],
        far_pairs=[
            (TransactionKind("p2p"), TransactionKind("wire")),
            (TransactionKind("purchase"), TransactionKind("deposit")),
        ],
    ),
    ClassCase(
        CaseKind,
        valid=[
            CaseKind(k) for k in ["dispute", "fraud_report", "card_request"]
        ],
        invalid=[CaseKind("fraud report"), CaseKind("Dispute")],
        far_pairs=[(CaseKind("dispute"), CaseKind("fraud_report"))],
    ),
]


@pytest.mark.parametrize(
    ("case", "check"),
    [(case, check) for case in CASES for check in checks_for(case)],
    ids=[
        f"{case.cls.__name__}-{check.__name__}"
        for case in CASES
        for check in checks_for(case)
    ],
)
def test_each_finance_class_honours_the_contract(
    case: ClassCase[Any], check: ContractCheck
) -> None:
    check(case)


def test_the_loaded_pack_gives_every_value_class_and_core_classes_by_tag(
    loaded: LoadedPack,
) -> None:
    expected: list[type[ValueClass]] = [
        CardType,
        CaseKind,
        CounterpartyName,
        DayOfMonth,
        DepositKind,
        InterestRate,
        LastFour,
        LifecycleStatus,
        MonetaryAmount,
        ProductName,
        ReferenceNumber,
        TransactionKind,
        DayOffset,
        CalendarDate,
    ]

    assert loaded.value_classes == {cls.tag: cls for cls in expected}


def test_the_checking_and_savings_lists_share_no_name() -> None:
    assert set(CHECKING_PRODUCTS).isdisjoint(SAVINGS_PRODUCTS)


def test_no_product_list_repeats_a_name() -> None:
    # A repeat would vanish silently from ProductName's member set.
    lists = (CHECKING_PRODUCTS, SAVINGS_PRODUCTS, CARD_PRODUCTS)

    assert all(len(set(names)) == len(names) for names in lists)


def test_every_member_constant_in_the_module_is_valid() -> None:
    constants = [v for v in vars(values).values() if isinstance(v, _Member)]

    assert constants
    assert [c for c in constants if not c.is_valid()] == []


def test_every_member_of_every_pool_is_valid() -> None:
    members = [m for pool in POOLS.values() for m in pool.members]

    assert members
    assert [m for m in members if not m.is_valid()] == []


def test_sealing_counts_no_parent_constants_and_raises_when_none_remain() -> (
    None
):
    @dataclass(frozen=True)
    class Unlisted(LifecycleStatus):
        pass

    with pytest.raises(ValueError, match="Unlisted"):
        _seal(Unlisted, {"ACTIVE": LifecycleStatus("active")})


@pytest.mark.parametrize(
    ("value", "said"),
    [
        (_amount("1234.5"), "$1,234.50"),
        (_amount("0"), "$0.00"),
        (_rate("4.25"), "4.25%"),
        (_rate("26.4"), "26.40%"),
        (LastFour("4471"), "ending 4471"),
        (ReferenceNumber("48213"), "case 48213"),
        (LifecycleStatus("under_review"), "under review"),
        (ProductName(CARD_PRODUCTS[0]), CARD_PRODUCTS[0]),
        (
            CounterpartyName("Joyce, Miller and Coleman"),
            "Joyce, Miller and Coleman",
        ),
        (CaseKind("fraud_report"), "fraud report"),
        (CaseKind("card_request"), "card request"),
        (TransactionKind("bill_pay"), "bill payment"),
        (TransactionKind("p2p"), "p2p transfer"),
        (TransactionKind("purchase"), "purchase"),
    ],
    ids=str,
)
def test_values_render_as_the_dialogue_says_them(value: Any, said: str) -> None:
    assert value.render() == said


@pytest.mark.parametrize(
    ("day", "said"),
    [
        ("1", "the 1st"),
        ("2", "the 2nd"),
        ("3", "the 3rd"),
        ("4", "the 4th"),
        ("11", "the 11th"),
        ("12", "the 12th"),
        ("13", "the 13th"),
        ("21", "the 21st"),
        ("22", "the 22nd"),
        ("23", "the 23rd"),
        ("28", "the 28th"),
        ("15.0", "the 15th"),
    ],
)
def test_a_day_of_the_month_is_said_as_an_english_ordinal(
    day: str, said: str
) -> None:
    assert _day(day).render() == said


def test_identifiers_are_unique_in_their_scope_and_others_have_none() -> None:
    scoped = {LastFour, ReferenceNumber}
    unscoped = [case.cls for case in CASES if case.cls not in scoped]

    assert LastFour.scope is UniquenessScope.SCENARIO
    assert ReferenceNumber.scope is UniquenessScope.TYPE
    assert all(cls.scope is UniquenessScope.NONE for cls in unscoped)


@pytest.mark.parametrize(
    "sampler",
    [
        Range(MonetaryAmount, Decimal("3"), Decimal("400"), Decimal("0.01")),
        Range(
            InterestRate, Decimal("17.99"), Decimal("29.99"), Decimal("0.01")
        ),
        Range(DayOfMonth, Decimal("1"), Decimal("28"), Decimal("1")),
    ],
    ids=lambda sampler: sampler.cls.__name__,
)
def test_every_range_point_is_valid_and_found_at_its_index(
    sampler: Any,
) -> None:
    for index in range(sampler.size()):
        value = sampler.at(index)

        assert value.is_valid(), f"invalid at {index}: {value}"
        assert sampler.index_of(value) == index


def test_a_rate_and_an_amount_with_one_number_are_not_equal() -> None:
    amount: object = _amount("5.00")

    assert _rate("5.00") != amount


def test_last_four_near_zone_is_every_one_digit_change_and_swap() -> None:
    near = set(LastFour("4471").near())

    # 4 places × 9 other digits, plus the swaps 4-7 and 7-1: swapping the
    # two 4s changes nothing.
    assert len(near) == 4 * 9 + 2


def test_counterparty_names_are_equal_whatever_their_case_and_punctuation() -> (
    None
):
    spelled = CounterpartyName("Chang-Fisher")
    said = CounterpartyName("chang fisher")

    assert spelled == said
    assert hash(spelled) == hash(said)
    # Equal, yet each is said as it is spelled.
    assert spelled.render() == "Chang-Fisher"
    assert said.render() == "chang fisher"


def test_counterparty_names_with_other_letters_are_not_equal() -> None:
    assert CounterpartyName("Chang-Fisher") != CounterpartyName("Chang-Fischer")
    assert CounterpartyName("Smith LLC") != CounterpartyName("Smith PLC")


def test_a_counterparty_name_is_not_equal_to_a_product_with_its_text() -> None:
    product: object = ProductName(CARD_PRODUCTS[0])

    assert CounterpartyName(CARD_PRODUCTS[0]) != product
