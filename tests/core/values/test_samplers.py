import random
from decimal import Decimal
from typing import Any

import pytest

from mbench.core.values.samplers import (
    Block,
    ByValue,
    Choice,
    Range,
    Read,
    Step,
    draw,
    draw_step,
)
from mbench.packs.spec import Pool
from tests.testpack.values import (
    DepositKind,
    InterestRate,
    MonetaryAmount,
    ProductName,
)

CHECKING = DepositKind("checking")
SAVINGS = DepositKind("savings")
FEES = tuple(MonetaryAmount(Decimal(d)) for d in ("0", "5", "10", "12", "15"))
POOLS = {
    "checking_products": Pool(
        ProductName,
        (ProductName("Everyday Checking"), ProductName("Basic Checking")),
    ),
    "savings_products": Pool(ProductName, (ProductName("Goal Saver"),)),
}
SAVINGS_RATES = Range(
    InterestRate, Decimal("0.01"), Decimal("4.50"), Decimal("0.01")
)
RATE_STEP = Step(SAVINGS_RATES, Decimal("0.05"), Decimal("0.50"))


def _rate(text: str) -> InterestRate:
    return InterestRate(Decimal(text))


def _amount(text: str) -> MonetaryAmount:
    return MonetaryAmount(Decimal(text))


def _stream(seed: int = 0) -> random.Random:
    return random.Random(seed)


def _rates(low: str, high: str, step: str) -> Range[InterestRate]:
    return Range(InterestRate, Decimal(low), Decimal(high), Decimal(step))


def _amounts(low: str, high: str, step: str) -> Range[MonetaryAmount]:
    return Range(MonetaryAmount, Decimal(low), Decimal(high), Decimal(step))


def test_a_choice_draws_only_from_its_inline_list_and_reaches_each() -> None:
    stream = _stream()
    drawn = {draw(Choice(FEES), stream) for _ in range(200)}

    assert drawn == set(FEES)


def test_a_choice_draws_from_a_pool_named_in_the_pack() -> None:
    stream = _stream()
    drawn = {
        draw(Choice("checking_products"), stream, pools=POOLS)
        for _ in range(100)
    }

    assert drawn == set(POOLS["checking_products"].members)


def test_a_choice_naming_a_missing_pool_is_an_error() -> None:
    with pytest.raises(LookupError, match="no pool named 'merchants'"):
        draw(Choice("merchants"), _stream(), pools=POOLS)


def test_a_choice_never_draws_an_option_of_zero_weight() -> None:
    sampler = Choice((CHECKING, SAVINGS), weights=(1, 0))
    stream = _stream()

    assert {draw(sampler, stream) for _ in range(100)} == {CHECKING}


def test_a_choice_follows_its_weights() -> None:
    sampler = Choice((CHECKING, SAVINGS), weights=(0.6, 0.4))
    stream = _stream()
    draws = [draw(sampler, stream) for _ in range(2000)]

    assert 1100 < draws.count(CHECKING) < 1300


def test_a_choice_left_with_only_zero_weights_cannot_draw() -> None:
    sampler = Choice((CHECKING, SAVINGS), weights=(1, 0))

    assert draw(sampler, _stream(), exclude=[CHECKING]) is None


def test_a_choice_whose_weights_do_not_match_its_options_is_an_error() -> None:
    with pytest.raises(ValueError, match="2 weights for 1 options"):
        draw(Choice("savings_products", weights=(1, 1)), _stream(), pools=POOLS)


def test_a_range_lands_only_on_its_step_and_reaches_both_ends() -> None:
    sampler = Range(
        MonetaryAmount, Decimal("500"), Decimal("2000"), Decimal("500")
    )
    stream = _stream()
    drawn = {draw(sampler, stream) for _ in range(200)}

    assert drawn == {_amount(a) for a in ("500", "1000", "1500", "2000")}


def test_a_range_whose_low_is_above_its_high_is_an_error() -> None:
    with pytest.raises(ValueError, match="low 2 is above high 1"):
        Range(MonetaryAmount, Decimal("2"), Decimal("1"), Decimal("1"))


def test_a_range_whose_span_is_not_whole_steps_stops_below_its_high() -> None:
    sampler = Range(MonetaryAmount, Decimal("0"), Decimal("1"), Decimal("0.3"))
    stream = _stream()
    drawn = {draw(sampler, stream) for _ in range(200)}

    assert drawn == {_amount(a) for a in ("0", "0.3", "0.6", "0.9")}


def test_by_value_draws_with_the_branch_for_the_value_read() -> None:
    sampler: ByValue[ProductName] = ByValue(
        "kind",
        {
            CHECKING: Choice("checking_products"),
            SAVINGS: Choice("savings_products"),
        },
    )
    stream = _stream()
    drawn = {
        draw(sampler, stream, pools=POOLS, values={"kind": SAVINGS})
        for _ in range(20)
    }

    assert drawn == {ProductName("Goal Saver")}


def test_by_value_reading_a_relation_not_yet_written_is_an_error() -> None:
    sampler: ByValue[MonetaryAmount] = ByValue("kind", {CHECKING: Choice(FEES)})

    with pytest.raises(LookupError, match="reads 'kind', which has no value"):
        draw(sampler, _stream())


def test_by_value_without_a_branch_for_the_value_read_is_an_error() -> None:
    sampler: ByValue[MonetaryAmount] = ByValue("kind", {CHECKING: Choice(FEES)})

    with pytest.raises(LookupError, match="has no branch for"):
        draw(sampler, _stream(), values={"kind": SAVINGS})


def test_a_step_moves_either_way_by_a_size_within_its_limits() -> None:
    current = _rate("1.00")
    stream = _stream()
    draws = [draw_step(RATE_STEP, current, stream) for _ in range(500)]

    gaps = {abs(r.payload - current.payload) for r in draws if r is not None}
    assert min(gaps) >= Decimal("0.05")
    assert max(gaps) <= Decimal("0.50")
    assert all(r is not None and r.is_valid() for r in draws)
    assert any(r is not None and r.payload < current.payload for r in draws)
    assert any(r is not None and r.payload > current.payload for r in draws)


def test_a_step_reaches_its_largest_size_and_both_ends_of_its_range() -> None:
    sampler = Step(
        Range(InterestRate, Decimal("1.00"), Decimal("1.20"), Decimal("0.05")),
        Decimal("0.05"),
        Decimal("0.10"),
    )
    stream = _stream()

    draws = {draw_step(sampler, _rate("1.10"), stream) for _ in range(200)}

    assert draws == {_rate(r) for r in ("1.00", "1.05", "1.15", "1.20")}


def test_a_step_at_the_bottom_of_its_range_only_moves_up() -> None:
    sampler = Step(
        Range(InterestRate, Decimal("0.00"), Decimal("0.50"), Decimal("0.01")),
        Decimal("0.05"),
        Decimal("0.50"),
    )
    stream = _stream()
    draws = [draw_step(sampler, _rate("0"), stream) for _ in range(200)]

    assert all(r is not None and r.payload >= Decimal("0.05") for r in draws)


def test_a_step_never_returns_the_current_value() -> None:
    # A one-value range leaves the current value as the only candidate.
    sampler = Step(
        Range(InterestRate, Decimal("1.00"), Decimal("1.00"), Decimal("0.01")),
        Decimal("0.00"),
        Decimal("0.50"),
    )

    assert draw_step(sampler, _rate("1.00"), _stream()) is None


def test_a_choice_as_a_step_draws_another_member_of_its_list() -> None:
    stream = _stream()
    draws = {draw_step(Choice(FEES), FEES[2], stream) for _ in range(200)}

    assert draws == set(FEES) - {FEES[2]}


def test_a_step_reads_earlier_values_through_by_value() -> None:
    sampler: ByValue[InterestRate] = ByValue(
        "kind",
        {
            CHECKING: Step(
                Range(
                    InterestRate, Decimal("0"), Decimal("0.50"), Decimal("0.01")
                ),
                Decimal("0.05"),
                Decimal("0.50"),
            ),
            SAVINGS: RATE_STEP,
        },
    )
    stream = _stream()
    draws = [
        draw_step(sampler, _rate("0.40"), stream, values={"kind": CHECKING})
        for _ in range(200)
    ]

    assert all(r is not None and r.payload <= Decimal("0.50") for r in draws)


def test_a_step_drawn_as_a_first_value_is_an_error() -> None:
    with pytest.raises(ValueError, match="a step needs the current value"):
        draw(RATE_STEP, _stream())


AMOUNTS_BY_FIVE = Range(
    MonetaryAmount, Decimal("0"), Decimal("50"), Decimal("5")
)


@pytest.mark.parametrize(
    ("smallest", "largest", "reason"),
    [
        pytest.param("-5", "10", "below zero", id="smallest-below-zero"),
        pytest.param("15", "10", "above largest", id="smallest-above-largest"),
        pytest.param("3", "10", "size 3 is not", id="smallest-off-the-step"),
        pytest.param("5", "12", "size 12 is not", id="largest-off-the-step"),
    ],
)
def test_a_step_with_bad_sizes_is_refused_when_built(
    smallest: str, largest: str, reason: str
) -> None:
    with pytest.raises(ValueError, match=reason):
        Step(AMOUNTS_BY_FIVE, Decimal(smallest), Decimal(largest))


def test_a_step_whose_smallest_size_is_zero_is_built() -> None:
    Step(AMOUNTS_BY_FIVE, Decimal("0"), Decimal("10"))


@pytest.mark.parametrize(
    "current",
    [
        pytest.param("37", id="between-points"),
        pytest.param("80", id="above-the-range"),
    ],
)
def test_a_step_from_a_value_not_a_point_of_its_range_is_an_error(
    current: str,
) -> None:
    sampler = Step(AMOUNTS_BY_FIVE, Decimal("5"), Decimal("10"))

    with pytest.raises(ValueError, match="not a point of"):
        draw_step(sampler, _amount(current), _stream())


def test_a_choice_never_returns_an_excluded_value() -> None:
    stream = _stream()
    excluded = FEES[:3]
    draws = {draw(Choice(FEES), stream, exclude=excluded) for _ in range(200)}

    assert draws == set(FEES[3:])


def test_a_choice_with_every_option_excluded_cannot_draw() -> None:
    assert draw(Choice(FEES), _stream(), exclude=FEES) is None


def test_a_range_never_returns_an_excluded_value() -> None:
    sampler = Range(
        MonetaryAmount, Decimal("0"), Decimal("1.00"), Decimal("0.01")
    )
    excluded = [_amount(f"0.{n:02}") for n in range(0, 100, 2)]
    stream = _stream()
    draws = {draw(sampler, stream, exclude=excluded) for _ in range(2000)}

    assert draws.isdisjoint(excluded)
    assert len(draws) == 101 - len(excluded)


def test_a_range_with_every_value_excluded_cannot_draw() -> None:
    sampler = Range(MonetaryAmount, Decimal("5"), Decimal("15"), Decimal("5"))
    excluded = [_amount("5"), _amount("10"), _amount("15")]

    assert draw(sampler, _stream(), exclude=excluded) is None


def test_exclusion_compares_values_canonically() -> None:
    sampler = Range(
        InterestRate, Decimal("26.40"), Decimal("26.41"), Decimal("0.01")
    )
    stream = _stream()

    # 26.4 is the value 26.40.
    draws = {draw(sampler, stream, exclude=[_rate("26.4")]) for _ in range(50)}

    assert draws == {_rate("26.41")}


def test_exclusions_off_the_range_or_of_another_class_are_ignored() -> None:
    sampler = Range(MonetaryAmount, Decimal("5"), Decimal("10"), Decimal("5"))
    # 15 is one step past the top of the range, 20 is further off.
    excluded = [
        _amount("7.50"),
        _amount("15"),
        _amount("20"),
        _rate("5"),
        CHECKING,
    ]
    stream = _stream()

    drawn = {draw(sampler, stream, exclude=excluded) for _ in range(50)}

    assert drawn == {_amount("5"), _amount("10")}


def test_a_step_never_returns_an_excluded_value() -> None:
    stream = _stream()
    excluded = [_rate("1.05"), _rate("0.95")]
    draws = {
        draw_step(RATE_STEP, _rate("1.00"), stream, exclude=excluded)
        for _ in range(500)
    }

    assert draws.isdisjoint(excluded)


def test_a_step_with_every_candidate_excluded_cannot_draw() -> None:
    sampler = Step(
        Range(InterestRate, Decimal("1.00"), Decimal("1.10"), Decimal("0.05")),
        Decimal("0.05"),
        Decimal("0.05"),
    )

    assert (
        draw_step(
            sampler,
            _rate("1.05"),
            _stream(),
            exclude=[_rate("1.00"), _rate("1.10")],
        )
        is None
    )


@pytest.mark.parametrize(
    ("first", "holds"),
    [
        (_rates("1.00", "2.00", "0.05"), True),
        (_rates("1.00", "2.00", "0.10"), True),
        (_rates("1.00", "2.00", "0.01"), False),
        (_rates("1.01", "2.01", "0.05"), False),
        (_rates("1.20", "1.50", "0.10"), True),
        (_rates("1.00", "1.80", "0.05"), True),
        (_rates("1.00", "2.05", "0.05"), False),
        (_amounts("1.00", "2.00", "0.05"), False),
    ],
    ids=[
        "same-points",
        "coarser-first",
        "finer-first",
        "offset-start",
        "later-start",
        "earlier-end",
        "past-high",
        "another-class",
    ],
)
def test_a_range_holds_every_point_of_another_only_if_each_lands_on_it(
    first: Range[Any], holds: bool
) -> None:
    within = _rates("1.00", "2.00", "0.05")

    assert within.holds_every_point_of(first) is holds


def test_by_value_passes_exclusions_to_its_branch() -> None:
    sampler: ByValue[MonetaryAmount] = ByValue("kind", {CHECKING: Choice(FEES)})

    assert (
        draw(sampler, _stream(), values={"kind": CHECKING}, exclude=FEES)
        is None
    )


@pytest.mark.parametrize(
    "sampler",
    [
        Choice(FEES),
        Choice((CHECKING, SAVINGS), weights=(0.6, 0.4)),
        SAVINGS_RATES,
    ],
    ids=["choice", "weighted-choice", "range"],
)
def test_the_same_seed_gives_the_same_draws(sampler: Block[Any]) -> None:
    def draws(seed: int) -> list[Any]:
        stream = _stream(seed)
        return [draw(sampler, stream) for _ in range(50)]

    assert draws(11) == draws(11)
    assert draws(11) != draws(12)


def test_the_same_seed_gives_the_same_steps() -> None:
    def steps(seed: int) -> list[InterestRate | None]:
        stream = _stream(seed)
        return [draw_step(RATE_STEP, _rate("2.00"), stream) for _ in range(50)]

    assert steps(5) == steps(5)
    assert steps(5) != steps(6)


PRODUCTS = ByValue[ProductName](
    "kind",
    {
        CHECKING: Choice("checking_products"),
        SAVINGS: Choice((ProductName("Goal Saver"), ProductName("Rainy Day"))),
    },
)


def test_a_choice_of_a_pool_names_it_and_can_draw_its_members() -> None:
    sampler = Choice[ProductName]("checking_products")

    assert sampler.reads() == ()
    assert sampler.pools() == {"checking_products"}
    assert sampler.inline_options() == frozenset()
    assert sampler.producible(POOLS) == set(POOLS["checking_products"].members)


def test_a_choice_of_a_pool_not_given_can_draw_nothing() -> None:
    assert Choice[ProductName]("merchants").producible(POOLS) == frozenset()


def test_an_inline_choice_lists_its_options_and_names_no_pool() -> None:
    sampler = Choice(FEES)

    assert sampler.reads() == ()
    assert sampler.pools() == frozenset()
    assert sampler.inline_options() == set(FEES)
    assert sampler.producible({}) == set(FEES)


@pytest.mark.parametrize(
    "sampler", [SAVINGS_RATES, RATE_STEP], ids=["range", "step"]
)
def test_a_range_or_step_answers_nothing_and_is_open_ended(
    sampler: Block[Any],
) -> None:
    assert sampler.reads() == ()
    assert sampler.pools() == frozenset()
    assert sampler.inline_options() == frozenset()
    assert sampler.producible(POOLS) is None


def test_by_value_reads_its_relation_with_its_branch_keys() -> None:
    assert PRODUCTS.reads() == (Read("kind", frozenset({CHECKING, SAVINGS})),)


def test_by_value_answers_through_its_branches() -> None:
    assert PRODUCTS.pools() == {"checking_products"}
    assert PRODUCTS.inline_options() == {
        ProductName("Goal Saver"),
        ProductName("Rainy Day"),
    }
    assert PRODUCTS.producible(POOLS) == frozenset(
        {
            ProductName("Everyday Checking"),
            ProductName("Basic Checking"),
            ProductName("Goal Saver"),
            ProductName("Rainy Day"),
        }
    )


def test_by_value_leaves_out_a_branch_pool_not_given() -> None:
    assert PRODUCTS.producible({}) == frozenset(
        {ProductName("Goal Saver"), ProductName("Rainy Day")}
    )


@pytest.mark.parametrize(
    "open_branch", [SAVINGS_RATES, RATE_STEP], ids=["range", "step"]
)
def test_by_value_with_an_open_ended_branch_is_open_ended(
    open_branch: Block[InterestRate],
) -> None:
    sampler = ByValue[InterestRate](
        "kind", {CHECKING: Choice((_rate("0.01"),)), SAVINGS: open_branch}
    )

    assert sampler.producible(POOLS) is None


def test_by_value_reads_every_nested_by_value_in_tree_order() -> None:
    sampler = ByValue[ProductName](
        "kind",
        {
            CHECKING: PRODUCTS,
            SAVINGS: ByValue("monthly_fee", {FEES[0]: PRODUCTS}),
        },
    )

    assert sampler.reads() == (
        Read("kind", frozenset({CHECKING, SAVINGS})),
        Read("kind", frozenset({CHECKING, SAVINGS})),
        Read("monthly_fee", frozenset({FEES[0]})),
        Read("kind", frozenset({CHECKING, SAVINGS})),
    )


def _savings_by_kind(savings: Block[InterestRate]) -> Block[InterestRate]:
    """A rate by deposit kind, checking a plain `Choice`."""

    return ByValue[InterestRate](
        "kind", {CHECKING: Choice((_rate("0.01"),)), SAVINGS: savings}
    )


def _nested(leaf: Block[InterestRate]) -> Block[InterestRate]:
    """The leaf one `ByValue` below the savings branch."""

    return _savings_by_kind(
        ByValue[InterestRate]("monthly_fee", {FEES[0]: leaf})
    )


@pytest.mark.parametrize(
    ("sampler", "needs_current", "draws_from_a_range"),
    [
        pytest.param(Choice(FEES), False, False, id="choice"),
        pytest.param(SAVINGS_RATES, False, True, id="range"),
        # It moves among its range's points, not picks one.
        pytest.param(RATE_STEP, True, False, id="step"),
        pytest.param(PRODUCTS, False, False, id="by-value-of-choices"),
        pytest.param(
            _savings_by_kind(RATE_STEP), True, False, id="by-value-step-branch"
        ),
        pytest.param(
            _savings_by_kind(SAVINGS_RATES),
            False,
            True,
            id="by-value-range-branch",
        ),
        pytest.param(_nested(RATE_STEP), True, False, id="nested-step-branch"),
        pytest.param(
            _nested(SAVINGS_RATES), False, True, id="nested-range-branch"
        ),
    ],
)
def test_a_sampler_says_whether_it_steps_or_draws_from_a_range(
    sampler: Block[Any], needs_current: bool, draws_from_a_range: bool
) -> None:
    assert sampler.needs_current() is needs_current
    assert sampler.draws_from_a_range() is draws_from_a_range
