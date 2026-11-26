from pathlib import Path

import pytest

from mbench.config import (
    BadConfig,
    BenchmarkConfig,
    Grid,
    Tiers,
    load_config,
    parse_config,
)
from mbench.packs.lookup import UnknownPack

COMMITTED = Path(__file__).resolve().parent.parent / "benchmark.toml"


def _document(
    pack: str = '"finance"',
    edges: str = "[2, 5, 9]",
    mix: str = "[1, 3]",
    num_sessions: str = "[4, 8]",
) -> str:
    return (
        f"pack = {pack}\n"
        f"[tiers]\nedges = {edges}\nmix = {mix}\n"
        f"[grid]\nnum_sessions = {num_sessions}\n"
    )


GOOD = _document()


def _refusal(text: str) -> str:
    with pytest.raises(BadConfig) as refused:
        parse_config(text)

    return str(refused.value)


# Only that it loads: its numbers are placeholders, changed without a test.
def test_the_committed_file_loads() -> None:
    assert isinstance(load_config(COMMITTED), BenchmarkConfig)


def test_a_text_gives_its_config() -> None:
    assert parse_config(GOOD) == BenchmarkConfig(
        pack="finance",
        tiers=Tiers(edges=(2, 5, 9), mix=(1, 3)),
        grid=Grid(num_sessions=(4, 8)),
    )


def test_a_config_built_directly_is_checked_too() -> None:
    with pytest.raises(BadConfig) as refused:
        BenchmarkConfig(
            pack="lamps",
            tiers=Tiers(edges=(2, 5, 9), mix=(1, 3)),
            grid=Grid(num_sessions=(6,)),
        )

    assert refused.value.field == "grid.num_sessions"


@pytest.mark.parametrize(
    "edges",
    ["[2, 5, 5]", "[2, 9, 5]"],
    ids=["repeated", "decreasing"],
)
def test_edges_not_strictly_increasing_are_refused(edges: str) -> None:
    assert _refusal(_document(edges=edges)) == (
        "tiers.edges: not strictly increasing"
    )


@pytest.mark.parametrize(
    "edges",
    ["[2, 5]", "[2, 5, 9, 12]"],
    ids=["too_few", "too_many"],
)
def test_edges_not_one_more_than_the_mix_are_refused(edges: str) -> None:
    assert _refusal(_document(edges=edges)) == (
        "tiers.edges: needs 3 edges, one more than mix"
    )


# No edge below zero and each above the one before keeps the short band's
# upper edge above zero, so that rule needs no input of its own.
def test_a_negative_edge_is_refused() -> None:
    assert _refusal(_document(edges="[-2, 5, 9]")) == (
        "tiers.edges: a band starts below zero"
    )


def test_an_edge_at_zero_opens_the_short_band() -> None:
    assert parse_config(_document(edges="[0, 5, 9]")).tiers.edges == (0, 5, 9)


@pytest.mark.parametrize(
    ("mix", "edges"),
    [("[0, 4]", "[2, 5, 9]"), ("[-1, 5]", "[2, 5, 9]"), ("[]", "[2]")],
    ids=["zero_share", "negative_share", "no_shares"],
)
def test_a_mix_without_only_positive_shares_is_refused(
    mix: str, edges: str
) -> None:
    assert _refusal(_document(mix=mix, edges=edges)) == (
        "tiers.mix: needs one or more positive shares"
    )


@pytest.mark.parametrize(
    ("num_sessions", "problem"),
    [
        ("[4, 6]", "every level must be a positive multiple of 4"),
        ("[0]", "every level must be a positive multiple of 4"),
        ("[-4]", "every level must be a positive multiple of 4"),
        ("[]", "needs one or more levels"),
        ("[4, 8, 4]", "a level is repeated"),
    ],
    ids=["not_a_multiple", "zero", "negative", "none", "repeated"],
)
def test_levels_not_distinct_positive_multiples_of_the_mix_are_refused(
    num_sessions: str, problem: str
) -> None:
    assert _refusal(_document(num_sessions=num_sessions)) == (
        f"grid.num_sessions: {problem}"
    )


@pytest.mark.parametrize(
    ("text", "field"),
    [
        (GOOD.replace('pack = "finance"\n', ""), "pack"),
        (GOOD.replace("edges = [2, 5, 9]\n", ""), "tiers.edges"),
        (GOOD.replace("mix = [1, 3]\n", ""), "tiers.mix"),
        (GOOD.replace("num_sessions = [4, 8]\n", ""), "grid.num_sessions"),
        (GOOD.split("[grid]")[0], "grid"),
        ('pack = "finance"\n[grid]\nnum_sessions = [4]\n', "tiers"),
    ],
    ids=["pack", "edges", "mix", "num_sessions", "grid", "tiers"],
)
def test_a_missing_field_is_refused(text: str, field: str) -> None:
    assert _refusal(text) == f"{field}: missing"


@pytest.mark.parametrize(
    ("text", "field"),
    [
        (_document(pack="4"), "pack"),
        (_document(edges='"2, 5, 9"'), "tiers.edges"),
        (_document(edges="[2.0, 5, 9]"), "tiers.edges"),
        (_document(mix="[true, 3]"), "tiers.mix"),
        (_document(num_sessions='["4"]'), "grid.num_sessions"),
        ('pack = "finance"\ntiers = 3\n[grid]\nnum_sessions = [4]\n', "tiers"),
        ("grid = []\n" + GOOD.split("[grid]")[0], "grid"),
    ],
    ids=[
        "pack_not_text",
        "edges_not_a_list",
        "edge_a_float",
        "share_a_bool",
        "level_text",
        "tiers_not_a_table",
        "grid_not_a_table",
    ],
)
def test_a_mistyped_field_is_refused(text: str, field: str) -> None:
    assert _refusal(text).startswith(f"{field}: must be ")


@pytest.mark.parametrize(
    ("text", "field"),
    [
        ("seed = 3\n" + GOOD, "seed"),
        (GOOD.replace("mix = [1, 3]\n", "mix = [1, 3]\nm = 3\n"), "tiers.m"),
        (GOOD + "recall = [1, 2]\n", "grid.recall"),
    ],
    ids=["top_level", "in_tiers", "in_grid"],
)
def test_an_unknown_field_is_refused(text: str, field: str) -> None:
    assert _refusal(text) == f"{field}: unknown field"


# The pack lookup's own tests pin its message; here only that it is the cause.
def test_a_pack_no_concrete_pack_has_is_refused() -> None:
    with pytest.raises(BadConfig) as refused:
        parse_config(_document(pack='"kites"'))

    assert refused.value.field == "pack"
    assert isinstance(refused.value.__cause__, UnknownPack)


# The packs are looked up at load, so a test may build a config for its own.
def test_a_config_built_directly_may_name_a_test_pack() -> None:
    config = BenchmarkConfig(
        pack="lamps",
        tiers=Tiers(edges=(2, 5, 9), mix=(1, 3)),
        grid=Grid(num_sessions=(4,)),
    )

    assert config.pack == "lamps"
