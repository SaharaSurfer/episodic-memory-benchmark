import tomllib
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mbench.config import CELL_AXES, Cell, Grid, UnknownLevel

COMMITTED_TUNING_LIST = Path(__file__).resolve().parents[1] / "tuning.toml"

# A round's sample at each num_sessions level: three statuses, and every
# level of the five other axes, fit in ten.
CELLS_PER_RANK = 10

# A round builds one task from each cell of its list.
TUNING_TASKS_PER_CELL = 1

# The axes a cell names by value, the integers apart from the names.
_NUMBER_AXES = ("versions", "lures", "hops")
_NAME_AXES = ("mode", "status")


class BadTuningList(ValueError):
    """A tuning list breaks a rule; names the entry or the rank at fault."""

    def __init__(self, where: str, problem: str) -> None:
        """Hold where the fault is, and state it with the problem."""

        self.where = where
        super().__init__(f"{where}: {problem}")


def load_tuning_list(path: Path, grid: Grid) -> tuple[Cell, ...]:
    """The cells the tuning list at the path names, on the grid's levels."""

    return parse_tuning_list(path.read_text(encoding="utf-8"), grid)


def parse_tuning_list(text: str, grid: Grid) -> tuple[Cell, ...]:
    """The cells a tuning list's text names, in its order, checked."""

    document = tomllib.loads(text)

    strays = sorted(document.keys() - {"cells"})
    if strays:
        raise BadTuningList(strays[0], "unknown field")
    if "cells" not in document:
        raise BadTuningList("cells", "missing")
    entries = document["cells"]
    if not isinstance(entries, list):
        raise BadTuningList("cells", "must be a list")

    cells = tuple(
        _cell(f"cells[{place}]", entry, grid)
        for place, entry in enumerate(entries)
    )

    _no_cell_twice(cells)
    _full_ranks(cells, grid)

    return cells


def _cell(where: str, entry: object, grid: Grid) -> Cell:
    """The cell one entry names, its rank read as the grid's level."""

    if not isinstance(entry, dict):
        raise BadTuningList(where, "must be a table")
    strays = sorted(entry.keys() - set(CELL_AXES))
    if strays:
        raise BadTuningList(f"{where}.{strays[0]}", "unknown field")

    rank = _integer(entry, where, "num_sessions")
    ranks = len(grid.num_sessions)
    if not 0 <= rank < ranks:
        raise BadTuningList(
            f"{where}.num_sessions",
            f"no rank {rank}; the grid's ranks are 0 to {ranks - 1}",
        )

    # The grid reads a level from its text, as `--cell` names one.
    named = {axis: str(_integer(entry, where, axis)) for axis in _NUMBER_AXES}
    named |= {axis: _text(entry, where, axis) for axis in _NAME_AXES}
    named["num_sessions"] = str(grid.num_sessions[rank])
    try:
        return grid.cell(named)
    except UnknownLevel as unknown:
        listed = ", ".join(str(level) for level in unknown.levels)
        raise BadTuningList(
            f"{where}.{unknown.axis}",
            f"needs one of the levels {listed}: {unknown.said!r}",
        ) from None


def _integer(entry: Mapping[str, Any], where: str, axis: str) -> int:
    """The entry's integer on the axis, refused if missing or not one."""

    value = _value(entry, where, axis)
    # TOML's true and false read as Python bools, which are ints too.
    if not isinstance(value, int) or isinstance(value, bool):
        raise BadTuningList(f"{where}.{axis}", "must be an integer")

    return value


def _text(entry: Mapping[str, Any], where: str, axis: str) -> str:
    """The entry's string on the axis, refused if missing or not one."""

    value = _value(entry, where, axis)
    if not isinstance(value, str):
        raise BadTuningList(f"{where}.{axis}", "must be a string")

    return value


def _value(entry: Mapping[str, Any], where: str, axis: str) -> object:
    """The entry's value on the axis, refused if missing."""

    if axis not in entry:
        raise BadTuningList(f"{where}.{axis}", "missing")

    return entry[axis]


def _no_cell_twice(cells: Sequence[Cell]) -> None:
    """Refuse the first cell the list names again, with where it was first."""

    first: dict[Cell, int] = {}
    for place, cell in enumerate(cells):
        if cell in first:
            raise BadTuningList(
                f"cells[{place}]", f"the same cell as cells[{first[cell]}]"
            )
        first[cell] = place


def _full_ranks(cells: Sequence[Cell], grid: Grid) -> None:
    """Refuse a rank short of its count or missing a level of another axis."""

    counts = Counter(cell.num_sessions for cell in cells)
    for rank, level in enumerate(grid.num_sessions):
        where = f"rank {rank} (num_sessions {level})"
        if counts[level] != CELLS_PER_RANK:
            raise BadTuningList(
                where, f"holds {counts[level]} cells, needs {CELLS_PER_RANK}"
            )

        at_rank = [cell for cell in cells if cell.num_sessions == level]
        for axis in (*_NUMBER_AXES, *_NAME_AXES):
            held = {cell.level(axis) for cell in at_rank}
            for wanted in grid.levels()[axis]:
                if wanted not in held:
                    raise BadTuningList(where, f"no cell at {axis} {wanted}")
