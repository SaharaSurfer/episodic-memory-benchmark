from collections import Counter
from math import sqrt
from random import Random

from mbench.config import Band
from mbench.core.records.ids import NodeId
from mbench.scenario.choosers import (
    Candidate,
    CandidateKind,
    SessionContext,
    Uniform,
)

CTX = SessionContext(index=1, tier=0, band=Band(2, 5), said=0)


def _start(intent: str, *binding: str) -> Candidate:
    """A candidate starting the intent for the binding."""

    return Candidate(
        intent,
        CandidateKind.START,
        tuple(NodeId(entity) for entity in binding),
        disclosures=1,
    )


def test_uniform_picks_none_from_an_empty_list() -> None:
    assert Uniform().choose(CTX, [], Random(0)) is None


def _within_four_sigma(count: int, draws: int, p: float) -> bool:
    """Whether a binomial count lies within four standard deviations."""

    mean = draws * p
    return abs(count - mean) < 4 * sqrt(mean * (1 - p))


def test_uniform_picks_each_intent_alike_however_many_bindings_it_has() -> None:
    legal = [
        _start("many", "a"),
        _start("many", "b"),
        _start("many", "c"),
        _start("one", "d"),
    ]
    draws = 4000
    rng = Random(0)

    picked = Counter(Uniform().choose(CTX, legal, rng) for _ in range(draws))

    # Half go to each intent, and a third of "many"'s to each binding; a
    # flat pick over candidates would give "one" a quarter instead.
    assert _within_four_sigma(picked[legal[3]], draws, 1 / 2)
    for candidate in legal[:3]:
        assert _within_four_sigma(picked[candidate], draws, 1 / 6)
