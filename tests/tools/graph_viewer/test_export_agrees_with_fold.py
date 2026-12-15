import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import cast

import pytest

from mbench.challenge.spec import Status
from mbench.core.folds.graph import EdgeKind, Graph, Pair, fold_trace
from mbench.core.records.ids import NodeId
from mbench.core.records.log import Log
from mbench.packs.spec import InitAction
from mbench.startup import COMMITTED_CONFIG, load_benchmark
from tests.tools.graph_viewer.backbone import Exported, generate_backbone
from tests.tools.graph_viewer.tasks import worked_example_as
from tools.graph_viewer.challenge import challenge_export
from tools.graph_viewer.export import Export, Role, ScenarioFacts, ValueRow

ROOT = Path(__file__).resolve().parents[3]
HASH_SEEDS = ("1", "2")
# What the export says of its scenario, which no check here reads.
FACTS = ScenarioFacts(pack="finance", seed=0, num_sessions=12, levels=(12,))

# Prints the backbone's export as the server sends it, for a fresh process.
EXPORT_AND_PRINT = """
import json
from tests.tools.graph_viewer.backbone import generate_backbone
print(json.dumps(generate_backbone().export))
"""


@pytest.fixture(scope="module")
def backbone() -> Exported:
    """The generated backbone."""

    return generate_backbone()


@pytest.fixture(scope="module")
def conflicting() -> Exported:
    """The worked example's cell under conflicting, with a decoy conflict."""

    benchmark = load_benchmark(COMMITTED_CONFIG)
    # The batch's first task of the cell with a decoy conflict.
    task = worked_example_as(benchmark, Status.CONFLICTING, index=1)
    export = challenge_export(
        task.challenge, task.parameters.spec, benchmark.pack, FACTS
    )

    return Exported(task.challenge.merged_log, benchmark.pack, export)


@pytest.fixture(scope="module", params=["backbone", "conflicting"])
def scenario(request: pytest.FixtureRequest) -> Exported:
    """Every scenario the checks run on: a backbone, and a challenge's merged
    log, whose conflicts fork."""

    return cast(Exported, request.getfixturevalue(request.param))


@pytest.fixture(scope="module")
def log(scenario: Exported) -> Log:
    """The scenario's log."""

    return scenario.log


@pytest.fixture(scope="module")
def graph(scenario: Exported) -> Graph:
    """The graph fold of the scenario's log."""

    return fold_trace(scenario.log.records, scenario.pack)


@pytest.fixture(scope="module")
def export(scenario: Exported) -> Export:
    """The scenario's viewer export."""

    return scenario.export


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


def test_the_graph_is_not_trivial(graph: Graph) -> None:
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


def test_versions_count_the_places_of_the_update_chain(
    export: Export, graph: Graph
) -> None:
    for pair, rows in _chains(export).items():
        chain = graph.update_chain(pair)
        latest = graph.latest(pair)
        # Each earlier node has a place of its own. The latest end the chain
        # and share its last place: a conflict's two have no order.
        earlier = len(chain) - len(latest)
        places = [*range(1, earlier + 1), *[earlier + 1] * len(latest)]

        assert set(chain[earlier:]) == latest
        assert [row["id"] for row in rows] == [node.id for node in chain]
        assert [row["version"] for row in rows] == places
        assert {row["versions"] for row in rows} == {earlier + 1}


def test_contested_names_the_folds_other_latest_node(
    export: Export, graph: Graph
) -> None:
    for pair, rows in _chains(export).items():
        latest = {node.id for node in graph.latest(pair)}

        for row in rows:
            contested = len(latest) == 2 and row["id"] in latest
            (other,) = latest - {row["id"]} if contested else (None,)

            assert row["contested"] == other


def test_a_conflicting_challenge_contests_hs_pair_and_a_decoys(
    conflicting: Exported,
) -> None:
    # The checks above would pass on an export with no conflict, so the
    # challenge's must hold both kinds.
    export = conflicting.export
    challenge = export["challenge"]
    assert challenge is not None
    contested = {
        row["id"]: row["contested"]
        for row in export["values"]
        if row["contested"]
    }

    first, second = challenge["gold"]
    assert contested[first] == second
    assert any(
        Role.DECOY in export["roles"][node]["roles"] for node in contested
    )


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
    scenario: Exported,
) -> None:
    for entity in scenario.export["entities"]:
        assert entity["init_action"] is not None
        action = scenario.pack.action_types[entity["init_action"]]

        assert isinstance(action, InitAction)
        assert action.referent_type == entity["type"]


def test_every_value_is_framed_by_a_source_and_actiontype_of_the_pack(
    scenario: Exported,
) -> None:
    for value in scenario.export["values"]:
        frame = value["frame"]

        assert frame["source"] in scenario.pack.sources
        assert frame["action_type"] in scenario.pack.action_types


def test_a_backbone_has_no_roles_and_no_challenge(backbone: Exported) -> None:
    assert backbone.export["roles"] == {}
    assert backbone.export["challenge"] is None


def test_the_export_survives_a_json_round_trip(export: Export) -> None:
    assert json.loads(json.dumps(export)) == export


def test_the_same_scenario_key_gives_the_same_bytes(
    backbone: Exported,
) -> None:
    # In separate processes, so an export built in set order shows: one
    # process hashes strings the same way every time, and would hide it.
    first, second = (_export_in_a_fresh_process(s) for s in HASH_SEEDS)

    assert first == second == json.dumps(backbone.export) + "\n"
