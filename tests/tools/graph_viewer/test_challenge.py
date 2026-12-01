import datetime
import json
from dataclasses import replace

import pytest

from mbench.challenge.construction import Anchor, Challenge, Hop, Selector
from mbench.challenge.cue import CueEvent, CueForm, DatedCue
from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.config import Cell
from mbench.core.folds.graph import fold_trace
from mbench.core.records.ids import NodeId
from mbench.core.records.log import Disclosure, InitEvent, Link, Log, Record
from mbench.core.regeneration_log import RegenerationLog
from mbench.packs.spec import Direction, LoadedPack
from mbench.startup import COMMITTED_CONFIG, Benchmark, load_benchmark
from mbench.task import TaskParameters, task_parameters
from mbench.task_builder import Task, build_task
from tests.challenge.building import (
    FEW_SEEDS,
    HOP_LURE_TOP_UP,
    NO_LURE_UPDATES,
    ONE_VERSION,
    HopLureTopUp,
    built,
)
from tests.challenge.writer import LOOKALIKE_PACK, twin_backbone
from tests.packs.finance.tasks import (
    BATCH_SEED,
    WORKED_EXAMPLE,
    WORKED_EXAMPLE_TASK,
)
from tests.testpack.values import CardType, LastFour, LifecycleStatus
from tools.graph_viewer.challenge import (
    challenge_export,
    cue_text,
    selector_text,
)
from tools.graph_viewer.export import (
    ChallengeRow,
    Export,
    Origin,
    Role,
    ScenarioFacts,
    ValueRow,
)

FACTS = ScenarioFacts(pack="viewerpack", seed=3, num_sessions=6, levels=(6,))
# A card named by its type and last four, for the text renderings.
CARD = Anchor(
    "PAYMENT_CARD",
    {"cardType": CardType("debit"), "lastFour": LastFour("4471")},
)
DAY = datetime.date(2024, 11, 6)


def _export(
    challenge: Challenge, spec: ChallengeSpec, pack: LoadedPack
) -> Export:
    """The challenge's export under the tests' facts."""

    return challenge_export(challenge, spec, pack, FACTS)


def _roles(export: Export) -> dict[str, list[Role]]:
    """Each node's roles, leaving out the nodes with none."""

    return {
        node: row["roles"]
        for node, row in export["roles"].items()
        if row["roles"]
    }


def _nodes(export: Export) -> set[str]:
    """Every entity and value node the export lists."""

    return {
        *(entity["id"] for entity in export["entities"]),
        *(value["id"] for value in export["values"]),
    }


def _base_nodes(base: Log, pack: LoadedPack) -> set[str]:
    """Every node the backbone's own graph holds."""

    graph = fold_trace(base.records, pack)

    return {
        *(node.id for node in graph.entity_nodes()),
        *(node.id for node in graph.value_nodes()),
    }


def _named_by(record: Record) -> tuple[NodeId, ...]:
    """The nodes a record names: an INIT's entity, a disclosure's value."""

    if isinstance(record, InitEvent):
        return (record.new_id,)
    if isinstance(record, Disclosure) and not isinstance(record.value, Link):
        return (record.node_id,)

    return ()


def _task_export(task: Task, benchmark: Benchmark) -> Export:
    """The export of the task's challenge, built for its cell."""

    return _export(task.challenge, task.parameters.spec, benchmark.pack)


def _row(export: Export) -> ChallengeRow:
    """The export's challenge row, failing on a backbone's."""

    row = export["challenge"]
    assert row is not None

    return row


def _value(export: Export, node: str) -> ValueRow:
    """The export's row of the value node with this id."""

    (value,) = (row for row in export["values"] if row["id"] == node)

    return value


def _task(benchmark: Benchmark, parameters: TaskParameters) -> Task:
    """The task the parameters build, failing if it is left unfilled."""

    task = build_task(benchmark, parameters, RegenerationLog())
    assert isinstance(task, Task), task

    return task


@pytest.fixture(scope="module")
def benchmark() -> Benchmark:
    """The committed config and its pack."""

    return load_benchmark(COMMITTED_CONFIG)


@pytest.fixture(scope="module")
def worked_example(benchmark: Benchmark) -> Task:
    """The worked example's task: lures through a hop, decoys, a dated cue."""

    return _task(benchmark, WORKED_EXAMPLE_TASK)


@pytest.fixture(scope="module")
def worked_example_export(benchmark: Benchmark, worked_example: Task) -> Export:
    """The worked example's export."""

    return _task_export(worked_example, benchmark)


def _worked_example_as(benchmark: Benchmark, status: Status) -> Task:
    """A task of the worked example's cell under another status."""

    sessions = benchmark.config.grid.num_sessions[0]
    cell = Cell(sessions, replace(WORKED_EXAMPLE, status=status))

    return _task(benchmark, task_parameters(BATCH_SEED, cell, 0))


@pytest.fixture(scope="module")
def absent(benchmark: Benchmark) -> Task:
    """The worked example's cell under absent."""

    return _worked_example_as(benchmark, Status.ABSENT)


@pytest.fixture(scope="module")
def absent_export(benchmark: Benchmark, absent: Task) -> Export:
    """The absent task's export."""

    return _task_export(absent, benchmark)


@pytest.fixture(scope="module")
def conflicting(benchmark: Benchmark) -> Task:
    """The worked example's cell under conflicting."""

    return _worked_example_as(benchmark, Status.CONFLICTING)


def test_a_hop_and_a_lure_give_their_roles_and_mark_what_was_injected() -> None:
    scopes = HopLureTopUp()
    base = _base_nodes(scopes.log, scopes.pack)

    for seed in FEW_SEEDS:
        challenge = built(
            scopes.log,
            HOP_LURE_TOP_UP,
            pack=scopes.pack,
            task_seed=seed,
            config=NO_LURE_UPDATES,
        )
        (lure,) = challenge.evaluation_key.lookalikes
        assert lure.end is not None

        export = _export(challenge, HOP_LURE_TOP_UP, scopes.pack)

        # The pack weighs no decoy, so nothing else has a role.
        assert _roles(export) == {
            scopes.camera: [Role.NAMED],
            scopes.held: [Role.HOLDER],
            lure.entity: [Role.LURE],
            lure.end: [Role.PATH],
        }
        # The top-up writes the held telescope last, which leaves it base.
        assert {
            node
            for node, row in export["roles"].items()
            if row["origin"] is Origin.DELTA
        } == _nodes(export) - base


def test_a_lookalike_that_is_no_lure_at_hops_0_under_latest() -> None:
    base, scope, twin = twin_backbone()
    challenge = built(base, ONE_VERSION, pack=LOOKALIKE_PACK)
    named = challenge.evaluation_key.named
    assert named is not None
    (other,) = {scope, twin} - {named}

    export = _export(challenge, ONE_VERSION, LOOKALIKE_PACK)

    # Named and held are one entity at hops 0; nothing was injected.
    assert _roles(export) == {
        named: [Role.NAMED, Role.HOLDER],
        other: [Role.LOOKALIKE],
    }
    assert {row["origin"] for row in export["roles"].values()} == {Origin.BASE}
    row = _row(export)
    assert row["cue"] is None
    assert row["named"] == row["holder"] == named
    (gold,) = row["gold"]
    assert _value(export, gold)["entity"] == named


def test_every_node_has_a_row_and_only_the_injected_ones_are_delta(
    benchmark: Benchmark, worked_example: Task, worked_example_export: Export
) -> None:
    export = worked_example_export

    delta = {
        node
        for node, row in export["roles"].items()
        if row["origin"] is Origin.DELTA
    }

    nodes = _nodes(export)
    assert set(export["roles"]) == nodes
    # Its lures, their fresh holders and its decoys are all injected.
    assert delta
    assert delta == nodes - _base_nodes(worked_example.base_log, benchmark.pack)


def test_the_worked_example_gives_n_h_each_lure_and_its_holder_a_role(
    worked_example: Task, worked_example_export: Export
) -> None:
    challenge = worked_example.challenge
    key = challenge.evaluation_key
    relation = challenge.target_spec.selector.relation
    assert key.named is not None

    roles = _roles(worked_example_export)

    assert roles[key.named] == [Role.NAMED]
    # H is the one entity whose asked pair held gold.
    (holder,) = (node for node, held in roles.items() if Role.HOLDER in held)
    chain = challenge.g_noisy.update_chain((NodeId(holder), relation))
    assert key.gold in {node.value for node in chain}
    for lure in key.lookalikes:
        assert lure.lure
        assert lure.end is not None
        assert roles[lure.entity] == [Role.LURE]
        assert roles[lure.end] == [Role.PATH]


def test_every_node_a_decoy_made_is_a_decoy_and_no_other_is(
    benchmark: Benchmark, worked_example: Task, worked_example_export: Export
) -> None:
    challenge = worked_example.challenge
    # Read off each decoy injection's own records, not the merged log.
    named_by_decoys = {
        node
        for injection in challenge.injection_log
        if injection.decoy is not None
        for record in injection.accepted.records
        for node in _named_by(record)
    }

    roles = _roles(worked_example_export)

    decoys = {node for node, held in roles.items() if Role.DECOY in held}
    assert decoys
    # A decoy's record may re-say a node the backbone made, which is not its.
    injected = _nodes(worked_example_export) - _base_nodes(
        worked_example.base_log, benchmark.pack
    )
    assert decoys == named_by_decoys & injected


def test_the_oracle_set_and_the_dates_are_the_challenges(
    worked_example: Task, worked_example_export: Export
) -> None:
    challenge = worked_example.challenge
    row = worked_example_export["challenge"]
    assert row is not None

    dates = {s["index"]: s["date"] for s in worked_example_export["sessions"]}

    assert row["oracle_sessions"] == list(
        challenge.evaluation_key.oracle_sessions
    )
    # Every session of a challenge is dated.
    assert dates == {
        index: s.date and s.date.isoformat()
        for index, s in challenge.merged_log.sessions.items()
    }
    assert None not in dates.values()


def test_the_worked_examples_selector_and_cue_appear_as_text(
    worked_example: Task, worked_example_export: Export
) -> None:
    cue = worked_example.challenge.target_spec.cue
    assert cue is not None and cue.event is not None

    row = worked_example_export["challenge"]

    assert row is not None
    assert row["selector"] == (
        "PAYMENT_CARD (cardType credit · lastFour ending 1892)"
        " → hasCorrespondingAccount · hasInterestRate"
    )
    assert row["cue"] == f"event_other: {cue.event.entity} created"


def test_an_absent_challenge_scores_its_source_lure_and_names_no_entity(
    absent: Task, absent_export: Export
) -> None:
    challenge = absent.challenge
    key = challenge.evaluation_key
    assert key.absence is not None
    source = key.absence.source_lure
    relation = challenge.target_spec.selector.relation

    roles = _roles(absent_export)

    assert not any(
        Role.NAMED in held or Role.HOLDER in held for held in roles.values()
    )
    assert roles[source] == [Role.LURE]
    # The entity the source lure's path reaches holds the pair it is scored
    # on, and is marked as any lure's is.
    reached = [
        node
        for node, held in roles.items()
        if Role.PATH in held
        and tuple(
            value.value
            for value in challenge.g_noisy.update_chain(
                (NodeId(node), relation)
            )
        )
        == key.lure_values[source]
    ]
    assert len(reached) == 1
    assert reached != [source]


def test_the_worked_examples_row_gives_its_cell_n_h_and_the_version_asked(
    worked_example: Task, worked_example_export: Export
) -> None:
    key = worked_example.challenge.evaluation_key
    relation = worked_example.challenge.target_spec.selector.relation
    roles = _roles(worked_example_export)

    row = _row(worked_example_export)

    assert row["cell"] == {
        "versions": 4,
        "mode": Mode.DATED,
        "lures": 2,
        "status": Status.ANSWERABLE,
        "hops": 1,
    }
    assert row["named"] == key.named
    assert row["holder"] is not None
    assert roles[row["holder"]] == [Role.HOLDER]
    assert row["absence"] is None
    # Gold is the version asked's node on H's pair, which holds gold.
    (gold,) = row["gold"]
    value = _value(worked_example_export, gold)
    assert (value["entity"], value["relation"]) == (row["holder"], relation)
    assert value["version"] == key.version_asked
    (node,) = (
        node
        for node in worked_example.challenge.g_noisy.update_chain(
            (NodeId(row["holder"]), relation)
        )
        if node.id == gold
    )
    assert node.value == key.gold


def test_a_conflicting_challenges_gold_is_both_values_on_hs_pair(
    benchmark: Benchmark, conflicting: Task
) -> None:
    challenge = conflicting.challenge
    relation = challenge.target_spec.selector.relation
    export = _task_export(conflicting, benchmark)

    row = _row(export)

    assert row["cell"]["status"] == Status.CONFLICTING
    assert len(row["gold"]) == 2
    values = [_value(export, gold) for gold in row["gold"]]
    assert {(value["entity"], value["relation"]) for value in values} == {
        (row["holder"], relation)
    }
    assert all(value["latest"] for value in values)
    gold: frozenset[object] = frozenset(
        node.value
        for node in challenge.g_noisy.value_nodes()
        if node.id in row["gold"]
    )
    assert gold == challenge.evaluation_key.gold


def test_an_absent_challenges_row_gives_the_false_anchor_and_the_source_lure(
    absent: Task, absent_export: Export
) -> None:
    challenge = absent.challenge
    absence = challenge.evaluation_key.absence
    assert absence is not None
    (source,) = (
        entity
        for entity in absent_export["entities"]
        if entity["id"] == absence.source_lure
    )

    row = _row(absent_export)

    assert row["cell"]["status"] == Status.ABSENT
    assert (row["named"], row["holder"], row["gold"]) == (None, None, [])
    assert row["absence"] is not None
    assert row["absence"]["source_lure"] == absence.source_lure
    assert row["absence"]["edited_part"] == absence.edit.part
    # The false anchor is the one the selector names, which differs from
    # the source lure's on the edited part alone.
    false_anchor = row["absence"]["false_anchor"]
    assert row["selector"].startswith(f"{source['type']} ({false_anchor})")
    said = dict(part.split(" ", 1) for part in false_anchor.split(" · "))
    assert {
        part for part, value in said.items() if source["anchor"][part] != value
    } == {absence.edit.part}


def test_a_challenges_export_survives_a_json_round_trip(
    worked_example_export: Export,
) -> None:
    assert (
        json.loads(json.dumps(worked_example_export)) == worked_example_export
    )


@pytest.mark.parametrize(
    ("path", "text"),
    [
        ((), "PAYMENT_CARD (cardType debit · lastFour ending 4471) · status"),
        (
            (Hop("heldIn", Direction.FORWARD),),
            "PAYMENT_CARD (cardType debit · lastFour ending 4471)"
            " → heldIn · status",
        ),
        (
            (Hop("heldIn", Direction.BACKWARD),),
            "PAYMENT_CARD (cardType debit · lastFour ending 4471)"
            " ← heldIn · status",
        ),
    ],
    ids=["hops 0", "forward", "backward"],
)
def test_a_selector_reads_its_anchor_each_hop_and_the_relation(
    path: tuple[Hop, ...], text: str
) -> None:
    assert selector_text(Selector(CARD, "status", path)) == text


@pytest.mark.parametrize(
    ("cue", "text"),
    [
        (DatedCue(CueForm.EXACT, DAY), "exact: 2024-11-06"),
        (DatedCue(CueForm.COARSE, DAY), "coarse: November 2024"),
        (
            DatedCue(CueForm.EVENT_OWN, DAY, CueEvent(relation="limit")),
            "event_own: it limit changed",
        ),
        (
            DatedCue(
                CueForm.EVENT_OTHER,
                DAY,
                CueEvent(NodeId("c1"), "status", LifecycleStatus("closed")),
            ),
            "event_other: c1 status set to closed",
        ),
        (
            DatedCue(CueForm.EVENT_OTHER, DAY, CueEvent(NodeId("c1"))),
            "event_other: c1 created",
        ),
    ],
    ids=["exact", "coarse", "own update", "other status move", "other INIT"],
)
def test_a_cue_reads_its_form_and_what_it_gives(
    cue: DatedCue, text: str
) -> None:
    assert cue_text(cue) == text
