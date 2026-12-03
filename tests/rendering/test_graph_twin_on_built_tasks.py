import json
from datetime import date
from typing import cast

import pytest

from mbench.rendering.graph_twin import graph_twin
from mbench.startup import Benchmark
from mbench.task_builder import Task
from tests.rendering.built_tasks import PLACES
from tests.rendering.graph_twin_parser import (
    assert_round_trips,
    read_oracle_text,
)

pytestmark = pytest.mark.parametrize("name", list(PLACES))


def _lines(task: Task) -> tuple[str, ...]:
    """The task's graph twin, written from its G_noisy and session table."""

    challenge = task.challenge

    return graph_twin(challenge.g_noisy, challenge.merged_log.sessions).lines


def test_a_built_tasks_twin_parses_back_into_its_g_noisy(
    name: str, built: dict[str, Task], benchmark: Benchmark
) -> None:
    # The parser refuses a line that is not one JSON object on one line, and
    # the comparison holds each block to G_noisy's order, the merged log's.
    task = built[name]
    dates = {
        index: cast(date, row.date)
        for index, row in task.challenge.merged_log.sessions.items()
    }

    assert_round_trips(
        _lines(task), task.challenge.g_noisy, benchmark.pack, dates
    )


def test_a_built_tasks_twin_read_as_an_oracle_text_places_every_node(
    name: str, built: dict[str, Task], benchmark: Benchmark
) -> None:
    # Read as an oracle text, the full twin must place each entity by the
    # block writing its anchor, which is the block it entered in.
    task = built[name]
    g_noisy = task.challenge.g_noisy
    dates = {
        index: cast(date, row.date)
        for index, row in task.challenge.merged_log.sessions.items()
    }

    reading = read_oracle_text(_lines(task), benchmark.pack, dates)

    nodes = [node.id for node in g_noisy.entity_nodes()] + [
        node.id for node in g_noisy.value_nodes()
    ]
    assert reading.occurred_in == {
        node: g_noisy.occurred_in(node) for node in nodes
    }
    assert reading.unplaced == set()


def test_every_session_of_the_table_has_a_block_in_index_order(
    name: str, built: dict[str, Task]
) -> None:
    labels = [json.loads(line)["id"] for line in _lines(built[name])]

    # Every task here is at the smallest number of sessions, eight.
    assert labels == [
        "S-01",
        "S-02",
        "S-03",
        "S-04",
        "S-05",
        "S-06",
        "S-07",
        "S-08",
    ]
