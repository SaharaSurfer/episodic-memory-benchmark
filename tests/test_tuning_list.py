from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.config import Cell, Grid, load_config
from mbench.tuning_list import (
    COMMITTED_TUNING_LIST,
    BadTuningList,
    load_tuning_list,
    parse_tuning_list,
)

ROOT = Path(__file__).resolve().parent.parent

# The committed grid: num_sessions [16, 40, 64], every other axis whole.
GRID = load_config(ROOT / "benchmark.toml").grid

# Ten cells that cover every level of every axis but num_sessions: versions,
# mode, lures, status, hops.
TEN = [
    (1, "latest", 0, "answerable", 0),
    (2, "latest", 1, "answerable", 1),
    (4, "dated", 2, "answerable", 1),
    (1, "dated", 1, "conflicting", 0),
    (2, "dated", 2, "conflicting", 1),
    (4, "latest", 0, "conflicting", 1),
    (1, "dated", 2, "absent", 1),
    (2, "latest", 0, "absent", 0),
    (4, "latest", 1, "absent", 0),
    (1, "dated", 1, "answerable", 0),
]

# The same ten at each of the three ranks, rank by rank.
GOOD = [(rank, *cell) for rank in range(3) for cell in TEN]


def _entry(row: tuple[object, ...]) -> str:
    rank, versions, mode, lures, status, hops = row
    return (
        f"{{ num_sessions = {rank}, versions = {versions},"
        f' mode = "{mode}", lures = {lures}, status = "{status}",'
        f" hops = {hops} }}"
    )


def _text(rows: Sequence[tuple[object, ...]]) -> str:
    entries = ",\n".join(f"  {_entry(row)}" for row in rows)
    return f"cells = [\n{entries},\n]\n"


def _refusal(text: str, grid: Grid = GRID) -> str:
    with pytest.raises(BadTuningList) as refused:
        parse_tuning_list(text, grid)

    return str(refused.value)


def test_the_committed_list_loads_against_the_committed_config() -> None:
    cells = load_tuning_list(COMMITTED_TUNING_LIST, GRID)

    assert Counter(cell.num_sessions for cell in cells) == {
        16: 10,
        40: 10,
        64: 10,
    }


def test_the_committed_list_splits_each_levels_statuses_four_three_three() -> (
    None
):
    cells = load_tuning_list(COMMITTED_TUNING_LIST, GRID)

    for level in (16, 40, 64):
        statuses = Counter(
            cell.spec.status for cell in cells if cell.num_sessions == level
        )
        assert sorted(statuses.values()) == [3, 3, 4]


def test_the_committed_list_holds_the_hard_combinations_at_every_level() -> (
    None
):
    cells = load_tuning_list(COMMITTED_TUNING_LIST, GRID)

    for level in (16, 40, 64):
        for status in (Status.CONFLICTING, Status.ABSENT):
            hard = ChallengeSpec(
                versions=2 if status is Status.CONFLICTING else 1,
                mode=Mode.DATED,
                lures=2,
                status=status,
                hops=1,
            )
            assert Cell(level, hard) in cells


def test_the_list_gives_its_cells_in_order_with_ranks_at_the_grid_levels() -> (
    None
):
    cells = parse_tuning_list(_text(GOOD), GRID)

    assert len(cells) == 30
    assert cells[:2] == (
        Cell(16, ChallengeSpec(1, Mode.LATEST, 0, Status.ANSWERABLE, 0)),
        Cell(16, ChallengeSpec(2, Mode.LATEST, 1, Status.ANSWERABLE, 1)),
    )
    assert cells[29] == Cell(
        64, ChallengeSpec(1, Mode.DATED, 1, Status.ANSWERABLE, 0)
    )


def test_ranks_resolve_against_another_grids_levels() -> None:
    cells = parse_tuning_list(
        _text(GOOD), replace(GRID, num_sessions=(8, 20, 32))
    )

    assert [cells[0].num_sessions, cells[10].num_sessions] == [8, 20]
    assert cells[29].num_sessions == 32


def test_a_cell_given_twice_is_refused_naming_both() -> None:
    rows = list(GOOD)
    rows[19] = rows[12]

    assert _refusal(_text(rows)) == "cells[19]: the same cell as cells[12]"


def test_a_rank_with_nine_cells_is_refused_naming_it() -> None:
    rows = GOOD[:19] + GOOD[20:]

    assert _refusal(_text(rows)) == (
        "rank 1 (num_sessions 40): holds 9 cells, needs 10"
    )


def test_a_rank_with_eleven_cells_is_refused_naming_it() -> None:
    rows = [*GOOD, (2, 2, "dated", 0, "answerable", 0)]

    assert _refusal(_text(rows)) == (
        "rank 2 (num_sessions 64): holds 11 cells, needs 10"
    )


def test_a_grid_level_the_list_has_no_rank_for_is_refused() -> None:
    grid = replace(GRID, num_sessions=(16, 40, 64, 88))

    assert _refusal(_text(GOOD), grid) == (
        "rank 3 (num_sessions 88): holds 0 cells, needs 10"
    )


@pytest.mark.parametrize(
    ("axis", "level", "other"),
    [
        ("versions", 4, 2),
        ("mode", "dated", "latest"),
        ("lures", 2, 0),
        ("status", "conflicting", "absent"),
        ("hops", 1, 0),
    ],
)
def test_a_rank_missing_a_level_is_refused_naming_it(
    axis: str, level: object, other: object
) -> None:
    # Rank 2's cells at the level move to another; none lands on a cell
    # rank 2 already holds.
    place = ["versions", "mode", "lures", "status", "hops"].index(axis) + 1
    rows = [
        (*row[:place], other, *row[place + 1 :])
        if row[0] == 2 and row[place] == level
        else row
        for row in GOOD
    ]

    assert _refusal(_text(rows)) == (
        f"rank 2 (num_sessions 64): no cell at {axis} {level}"
    )


def test_a_rank_past_the_grids_levels_is_refused() -> None:
    rows = list(GOOD)
    rows[4] = (3, *rows[4][1:])

    assert _refusal(_text(rows)) == (
        "cells[4].num_sessions: no rank 3; the grid's ranks are 0 to 2"
    )


@pytest.mark.parametrize(
    ("entry", "problem"),
    [
        (
            '{ num_sessions = -1, versions = 1, mode = "latest",'
            ' lures = 0, status = "absent", hops = 0 }',
            "cells[0].num_sessions: no rank -1; the grid's ranks are 0 to 2",
        ),
        (
            '{ num_sessions = 0, versions = 3, mode = "latest",'
            ' lures = 0, status = "absent", hops = 0 }',
            "cells[0].versions: needs one of the levels 1, 2, 4: '3'",
        ),
        (
            '{ num_sessions = 0, versions = 1, mode = "Latest",'
            ' lures = 0, status = "absent", hops = 0 }',
            "cells[0].mode: needs one of the levels latest, dated: 'Latest'",
        ),
        (
            '{ num_sessions = 0, versions = 1, mode = "latest",'
            ' lures = "0", status = "absent", hops = 0 }',
            "cells[0].lures: must be an integer",
        ),
        (
            '{ num_sessions = 0, versions = 1, mode = "latest",'
            " lures = 0, status = 2, hops = 0 }",
            "cells[0].status: must be a string",
        ),
        (
            '{ num_sessions = 0, versions = 1, mode = "latest",'
            ' lures = 0, status = "absent", hops = true }',
            "cells[0].hops: must be an integer",
        ),
        (
            '{ num_sessions = 0, versions = 1, mode = "latest",'
            ' lures = 0, status = "absent" }',
            "cells[0].hops: missing",
        ),
        (
            '{ num_sessions = 0, versions = 1, mode = "latest",'
            ' lures = 0, status = "absent", hops = 0, m = 1 }',
            "cells[0].m: unknown field",
        ),
        ("3", "cells[0]: must be a table"),
    ],
    ids=[
        "rank_negative",
        "level_unknown",
        "level_misspelt",
        "number_as_text",
        "text_as_number",
        "bool",
        "axis_missing",
        "field_unknown",
        "not_a_table",
    ],
)
def test_a_bad_entry_is_refused_naming_its_place(
    entry: str, problem: str
) -> None:
    assert _refusal(f"cells = [{entry}]") == problem


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("", "cells: missing"),
        ("cells = 3", "cells: must be a list"),
        (f"{_text(GOOD)}seed = 7\n", "seed: unknown field"),
    ],
    ids=["empty", "not_a_list", "field_unknown"],
)
def test_a_bad_document_is_refused(text: str, problem: str) -> None:
    assert _refusal(text) == problem
