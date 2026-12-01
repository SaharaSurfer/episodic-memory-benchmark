import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from mbench.core.folds.graph import EdgeKind, Graph, Pair, fold_trace
from mbench.core.records.ids import NodeId
from mbench.core.records.log import Log
from mbench.packs.spec import InitAction
from tests.tools.graph_viewer.backbone import Backbone, generate_backbone
from tools.graph_viewer.export import Export, ValueRow

ROOT = Path(__file__).resolve().parents[3]
HASH_SEEDS = ("1", "2")

# Prints the backbone's export as the server sends it, for a fresh process.
EXPORT_AND_PRINT = """
import json
from tests.tools.graph_viewer.backbone import generate_backbone
print(json.dumps(generate_backbone().export))
"""


@pytest.fixture(scope="module")
def backbone() -> Backbone:
    """The generated backbone every test checks."""

    return generate_backbone()


@pytest.fixture(scope="module")
def log(backbone: Backbone) -> Log:
    """The backbone's base log."""

    return backbone.log


@pytest.fixture(scope="module")
def graph(backbone: Backbone) -> Graph:
    """The graph fold of the backbone's log."""

    return fold_trace(backbone.log.records, backbone.pack)


@pytest.fixture(scope="module")
def export(backbone: Backbone) -> Export:
    """The backbone's viewer export."""

    return backbone.export


def _chains(export: Export) -> dict[Pair, list[ValueRow]]:
    """The export's value rows grouped by pair, in the order listed."""

    chains: dict[Pair, list[ValueRow]] = defaultdict(list)
    for value in export["values"]:
        chains[(NodeId(value["entity"]), value["relation"])].append(value)

    return chains


def _occurred_in(graph: Graph) -> dict[NodeId, int]:
    """The session each entity node and value node entered the graph in."""

    return {
        edge.source: int(edge.target)
        for edge in graph.edges()
        if edge.kind is EdgeKind.OCCURRED_IN
    }


def _export_in_a_fresh_process(hash_seed: str) -> str:
    """The backbone's export as JSON text, made under the hash seed given."""

    env = {**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": str(ROOT)}
    done = subprocess.run(
        [sys.executable, "-c", EXPORT_AND_PRINT],
        env=env,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr

    return done.stdout


def test_the_backbone_is_not_trivial(graph: Graph) -> None:
    # Every check below would pass on an empty graph, so it must not be one.
    assert graph.entity_nodes()
    assert any(graph.mentions(node.id) for node in graph.value_nodes())
    assert any(edge.kind is EdgeKind.STRUCTURAL for edge in graph.edges())
    assert any(
        graph.versions((edge.source, str(edge.relation))) > 1
        for edge in graph.edges()
        if edge.kind is EdgeKind.VALUE
    )


def test_every_entity_node_appears_exactly_once(
    export: Export, graph: Graph
) -> None:
    ids = Counter(entity["id"] for entity in export["entities"])

    assert ids == Counter(node.id for node in graph.entity_nodes())


def test_every_value_node_appears_exactly_once(
    export: Export, graph: Graph
) -> None:
    ids = Counter(value["id"] for value in export["values"])

    assert ids == Counter(node.id for node in graph.value_nodes())


def test_every_node_carries_the_session_it_occurred_in(
    export: Export, graph: Graph
) -> None:
    exported = {
        row["id"]: row["session"]
        for row in [*export["entities"], *export["values"]]
    }

    assert exported == _occurred_in(graph)


def test_versions_run_from_1_in_update_chain_order(
    export: Export, graph: Graph
) -> None:
    for pair, rows in _chains(export).items():
        chain = graph.update_chain(pair)

        assert [row["id"] for row in rows] == [node.id for node in chain]
        assert [row["version"] for row in rows] == list(
            range(1, len(chain) + 1)
        )
        assert {row["versions"] for row in rows} == {graph.versions(pair)}


def test_latest_agrees_with_the_fold(export: Export, graph: Graph) -> None:
    for pair, rows in _chains(export).items():
        latest = {row["id"] for row in rows if row["latest"]}

        assert latest == {node.id for node in graph.latest(pair)}


def test_said_in_agrees_with_the_folds_mentions(
    export: Export, graph: Graph
) -> None:
    said_in = {value["id"]: value["said_in"] for value in export["values"]}

    assert said_in == {
        node.id: sorted(graph.mentions(node.id)) for node in graph.value_nodes()
    }


def test_links_are_exactly_the_folds_structural_edges(
    export: Export, graph: Graph
) -> None:
    links = Counter(
        (link["source"], link["target"], link["relation"])
        for link in export["links"]
    )

    assert links == Counter(
        (edge.source, edge.target, edge.relation)
        for edge in graph.edges()
        if edge.kind is EdgeKind.STRUCTURAL
    )


def test_a_link_carries_the_session_its_source_occurred_in(
    export: Export, graph: Graph
) -> None:
    # A link is written by its source's INIT, so it enters with the source.
    occurred_in = _occurred_in(graph)

    for link in export["links"]:
        assert link["session"] == occurred_in[NodeId(link["source"])]


def test_every_session_of_the_log_appears_with_its_tier(
    export: Export, log: Log
) -> None:
    exported = [(row["index"], row["tier"]) for row in export["sessions"]]

    assert exported == [
        (session.index, session.tier)
        for session in sorted(log.sessions.values(), key=lambda s: s.index)
    ]


def test_every_session_a_node_or_link_names_is_listed(
    export: Export, graph: Graph
) -> None:
    # The page draws an edge to each session a node or a link names, so each
    # must have its own row.
    listed = {row["index"] for row in export["sessions"]}
    named = {
        *(entity["session"] for entity in export["entities"]),
        *(value["session"] for value in export["values"]),
        *(
            session
            for value in export["values"]
            for session in value["said_in"]
        ),
        *(link["session"] for link in export["links"]),
    }

    assert graph.session_nodes() <= listed
    assert named <= listed


def test_every_entity_was_created_by_an_init_of_its_type(
    backbone: Backbone,
) -> None:
    for entity in backbone.export["entities"]:
        assert entity["init_action"] is not None
        action = backbone.pack.action_types[entity["init_action"]]

        assert isinstance(action, InitAction)
        assert action.referent_type == entity["type"]


def test_every_value_is_framed_by_a_source_and_actiontype_of_the_pack(
    backbone: Backbone,
) -> None:
    for value in backbone.export["values"]:
        frame = value["frame"]

        assert frame["source"] in backbone.pack.sources
        assert frame["action_type"] in backbone.pack.action_types


def test_a_backbone_has_no_roles_and_no_challenge(export: Export) -> None:
    assert export["roles"] == {}
    assert export["challenge"] is None


def test_the_export_survives_a_json_round_trip(export: Export) -> None:
    assert json.loads(json.dumps(export)) == export


def test_the_same_scenario_key_gives_the_same_bytes(export: Export) -> None:
    # In separate processes, so an export built in set order shows: one
    # process hashes strings the same way every time, and would hide it.
    first, second = (_export_in_a_fresh_process(s) for s in HASH_SEEDS)

    assert first == second == json.dumps(export) + "\n"
