from collections import Counter
from random import Random

import pytest

from mbench.challenge.draw import (
    DatedPosition,
    EvidencePosition,
    dated_position,
    position_of,
    stratified_order,
    version_asked,
)

FIRST = EvidencePosition.FIRST
MIDDLE = EvidencePosition.MIDDLE
LAST = EvidencePosition.LAST

type _Item = tuple[str, EvidencePosition, int]


def _relation(item: _Item) -> str:
    return item[0]


def _position(item: _Item) -> EvidencePosition:
    return item[1]


def _firsts(items: list[_Item], draws: int) -> Counter[_Item]:
    """How often each item is drawn first, over that many seeds from 0."""

    return Counter(
        next(stratified_order(items, _relation, _position, Random(seed)))
        for seed in range(draws)
    )


def test_every_item_is_drawn_once_whatever_the_seed() -> None:
    items = [
        ("rate", FIRST, 0),
        ("rate", FIRST, 1),
        ("rate", LAST, 2),
        ("fee", MIDDLE, 3),
        ("fee", MIDDLE, 4),
    ]

    for seed in range(20):
        order = list(
            stratified_order(items, _relation, _position, Random(seed))
        )

        assert sorted(order) == sorted(items)


def test_a_rare_relation_is_drawn_as_often_as_a_common_one() -> None:
    items = [("fee", FIRST, 0)] + [
        ("rate", FIRST, index) for index in range(1, 9)
    ]

    firsts = _firsts(items, 400)

    # Uniform over items would give the fee one draw in nine.
    assert 160 <= firsts[("fee", FIRST, 0)] <= 240


def test_a_sparse_third_is_drawn_as_often_as_a_crowded_one() -> None:
    items = [("rate", LAST, 0)] + [
        ("rate", FIRST, index) for index in range(1, 9)
    ]

    firsts = _firsts(items, 400)

    assert 160 <= firsts[("rate", LAST, 0)] <= 240


def test_the_redraw_is_stratified_over_the_items_left() -> None:
    middle = ("rate", MIDDLE, 0)
    items = [middle, ("rate", FIRST, 1), ("rate", FIRST, 2)]

    seconds: Counter[_Item] = Counter()
    for seed in range(2000):
        order = stratified_order(items, _relation, _position, Random(seed))
        first, second = next(order), next(order)
        if first != middle:
            seconds[second] += 1

    # With one first-third item drawn, each third holds one item, so a
    # redraw gives the middle one half. Weights fixed per item before the
    # first draw (a half, a quarter, a quarter) would give it two thirds.
    assert 0.43 <= seconds[middle] / seconds.total() <= 0.57


def test_a_session_falls_in_its_third_of_the_scenario() -> None:
    positions = [position_of(session, sessions=9) for session in range(1, 10)]

    assert positions == [FIRST] * 3 + [MIDDLE] * 3 + [LAST] * 3


def test_thirds_of_a_scenario_not_divisible_by_three_cover_it() -> None:
    positions = [position_of(session, sessions=8) for session in range(1, 9)]

    assert positions == [FIRST] * 3 + [MIDDLE] * 2 + [LAST] * 3


@pytest.mark.parametrize(
    ("versions", "positions"),
    [
        (4, ["first", "middle", "middle", "last"]),
        (2, ["first", "last"]),
        # The one version is the latest, as the latest mode asks it.
        (1, ["last"]),
    ],
)
def test_each_version_on_a_chain_has_its_dated_position(
    versions: int, positions: list[str]
) -> None:
    assert [dated_position(index, versions) for index in range(versions)] == [
        DatedPosition(position) for position in positions
    ]


@pytest.mark.parametrize("versions", [1, 2, 4])
def test_the_version_asked_is_any_version_on_the_chain(versions: int) -> None:
    asked = {version_asked(versions, Random(seed)) for seed in range(200)}

    assert asked == set(range(versions))


def test_the_version_asked_is_drawn_by_position_not_by_index() -> None:
    draws = 3000
    indices = Counter(version_asked(4, Random(seed)) for seed in range(draws))
    positions: Counter[DatedPosition] = Counter()
    for index, count in indices.items():
        positions[dated_position(index, 4)] += count

    # A third each. Uniform over the four indices would give the middle a
    # half and the first and the last a quarter each.
    assert all(
        0.30 <= positions[position] / draws <= 0.37
        for position in DatedPosition
    )
    # The middle is either inner version, half the time each.
    assert 0.4 <= indices[1] / (indices[1] + indices[2]) <= 0.6
