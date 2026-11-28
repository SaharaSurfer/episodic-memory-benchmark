from dataclasses import replace

from mbench.challenge.construction import (
    Challenge,
    Slot,
    SlotKind,
    SlotPoint,
    construct_challenge,
)
from mbench.challenge.spec import ChallengeSpec, Mode, Status
from mbench.config import parse_config
from mbench.core.folds.graph import fold_trace
from mbench.core.legality.replay import replay
from mbench.core.records.commands import MutateCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import (
    AcceptedCommand,
    Disclosure,
    InitEvent,
    IntentStep,
    Log,
    MutateEvent,
)
from mbench.core.step_groups import boundaries
from mbench.core.values.protocol import ValueClass
from mbench.packs.declared import Existing, Intent, MutateStep
from mbench.packs.spec import LoadedMutateStep, LoadedPack
from tests.benchmark_config import SMALL
from tests.challenge.writer import (
    CONDITION_UNASKED,
    PACK,
    Writer,
    condition_unasked,
)
from tests.packs.base.behaviour import (
    LOGBOOK,
    REPAIR_OR_RETIRE,
    SCOPE,
    with_intents,
)
from tests.packs.base.pack import (
    ASTRONOMER,
    CONDITION,
    MAGNIFICATION,
    OBSERVATORY,
    REFOCUS_TELESCOPE,
    REPAIR_TELESCOPE,
    RETIRE_TELESCOPE,
    TELESCOPE,
)
from tests.packs.base.values import EXTREME, HIGH, LOW, REPAIRING, RETIRED

CONFIG = parse_config(SMALL)

# Task seeds a property is checked over.
SEEDS = 30

TWO_VERSIONS = ChallengeSpec(
    versions=2,
    mode=Mode.LATEST,
    lures=0,
    status=Status.ANSWERABLE,
    hops=0,
)

# The observatory refocuses a telescope on its own, stated by its logbook:
# a second step a top-up of the magnification may mirror.
OBSERVATORY_REFOCUS = Intent(
    "observatory_refocus",
    roles={SCOPE: Existing(TELESCOPE)},
    steps=(
        MutateStep(
            REFOCUS_TELESCOPE,
            referent=SCOPE,
            initiator=OBSERVATORY.name,
            source=LOGBOOK,
        ),
    ),
)


def _one_version() -> tuple[Log, NodeId]:
    """A telescope set to low in session 1, then given a camera, repaired."""

    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    writer.attach(scope, 2)
    writer.repair(scope, 3)

    return writer.log, scope


def _built(
    base: Log,
    task_seed: int = 0,
    pack: LoadedPack = CONDITION_UNASKED,
    spec: ChallengeSpec = TWO_VERSIONS,
) -> Challenge:
    """The challenge built on the base, two versions unless told, or fail."""

    outcome = construct_challenge(base, pack, CONFIG, spec, task_seed)
    assert isinstance(outcome, Challenge), outcome

    return outcome


def _injected(challenge: Challenge) -> AcceptedCommand:
    """The challenge's one injected command."""

    (injection,) = challenge.injection_log

    return injection.accepted


def _command(challenge: Challenge) -> MutateCommand:
    """The challenge's one injected command, a top-up's MUTATE."""

    command = _injected(challenge).command
    assert isinstance(command, MutateCommand)

    return command


def _points(base: Log, pack: LoadedPack = CONDITION_UNASKED) -> set[SlotPoint]:
    """The slot points the top-up took over the seeds."""

    return {
        injection.point
        for seed in range(SEEDS)
        for injection in _built(base, seed, pack).injection_log
    }


def _ids(records: tuple[object, ...]) -> set[NodeId]:
    """Every node id the records allocated."""

    return {
        record.new_id if isinstance(record, InitEvent) else record.node_id
        for record in records
        if isinstance(record, InitEvent | Disclosure)
    }


def test_a_pair_one_version_short_gets_one_and_gold_is_the_injected_value() -> (
    None
):
    base, scope = _one_version()

    challenge = _built(base)

    chain = challenge.g_noisy.update_chain((scope, MAGNIFICATION))
    assert chain[0].value == LOW
    assert len(chain) == 2
    (event, *_) = _injected(challenge).records
    assert isinstance(event, MutateEvent)
    assert event.writes == {MAGNIFICATION: chain[-1].value}
    assert challenge.evaluation_key.gold == chain[-1].value


def test_the_injected_value_is_none_of_the_pairs_earlier_versions() -> None:
    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    writer.refocus(scope, 2, HIGH)
    writer.repair(scope, 3)
    three_versions = replace(TWO_VERSIONS, versions=3)

    golds = {
        _built(writer.log, seed, spec=three_versions).evaluation_key.gold
        for seed in range(SEEDS)
    }

    # A step moves off the current high by itself; the older low is the one
    # only the avoid-list keeps out, leaving extreme.
    assert golds == {EXTREME}


def test_the_injected_action_type_is_the_one_found_for_the_write() -> None:
    writer = Writer()
    scope = writer.install(1)
    writer.attach(scope, 2)

    # The condition, a status, moves on from observing by one action per
    # status it moves to: which one is found from the status drawn.
    found: dict[ValueClass, str] = {
        REPAIRING: REPAIR_TELESCOPE,
        RETIRED: RETIRE_TELESCOPE,
    }
    actions: set[str] = set()
    for seed in range(SEEDS):
        challenge = _built(writer.log, seed, PACK)
        if challenge.target_spec.selector.relation != CONDITION:
            continue
        command = _command(challenge)

        assert command.action_type == found[challenge.evaluation_key.gold]
        actions.add(command.action_type)

    assert actions == set(found.values())


def test_the_mirrored_step_is_logged_and_frames_the_injected_command() -> None:
    pack = condition_unasked(with_intents(OBSERVATORY_REFOCUS))
    base, _ = _one_version()

    framings: set[tuple[str, str | None]] = set()
    for seed in range(SEEDS):
        challenge = _built(base, seed, pack)
        command = _command(challenge)
        intent_step = _injected(challenge).intent_step
        assert intent_step is not None
        step = pack.intents[intent_step.intent].steps[intent_step.step]

        assert challenge.report.mirrored == (intent_step,)
        assert isinstance(step, LoadedMutateStep)
        assert step.action_type == command.action_type
        assert command.initiator == step.initiator
        assert command.source == step.source
        framings.add((command.initiator, command.source))

    # Both steps refocusing a telescope are drawn, each with its framing.
    assert framings == {(ASTRONOMER.name, None), (OBSERVATORY.name, LOGBOOK)}


def test_the_injection_takes_an_instance_above_the_bases_highest() -> None:
    writer = Writer()
    scope = writer.install(1)
    writer.repair(scope, 2, IntentStep(REPAIR_OR_RETIRE.name, 0, 7))
    writer.bring_back(scope, 3, IntentStep(REPAIR_OR_RETIRE.name, 1, 7))

    intent_step = _injected(_built(writer.log)).intent_step

    assert intent_step is not None
    assert intent_step.instance == 8


def test_the_injection_sits_at_a_step_group_boundary() -> None:
    writer = Writer()
    scope = writer.install(1)
    decision = IntentStep(REPAIR_OR_RETIRE.name, 1, 1)
    writer.repair(scope, 2, IntentStep(REPAIR_OR_RETIRE.name, 0, 1))
    # One step group of two commands: the return, an event and its
    # disclosure, then the camera.
    writer.bring_back(scope, 3, decision)
    writer.attach(scope, 3, decision)

    points = _points(writer.log)

    # Sessions 2 and 3, each at its start and after its one group: the
    # repair's records 0 and 1, then the return's 0 and 1 and the camera's
    # 2 to 5, so never after record 1 of session 3.
    assert points == {
        SlotPoint(2, -1),
        SlotPoint(2, 1),
        SlotPoint(3, -1),
        SlotPoint(3, 5),
    }


def test_the_injected_records_follow_the_record_their_point_names() -> None:
    base, _ = _one_version()

    for seed in range(SEEDS):
        challenge = _built(base, seed)
        (injection,) = challenge.injection_log
        point = injection.point
        injected = [
            origin.slot is not None
            for record, origin in zip(
                challenge.merged_log.records, challenge.origins, strict=True
            )
            if record.session == point.session
        ]

        # The session's base records up to the point, the injected, the rest.
        before = point.after + 1
        records = len(injection.accepted.records)
        assert injected == (
            [False] * before
            + [True] * records
            + [False] * (len(injected) - before - records)
        )


def test_a_point_in_the_session_that_wrote_the_pair_is_never_taken() -> None:
    base, _ = _one_version()

    points = _points(base)

    # The INIT wrote the pair in session 1, which takes one write a session.
    assert {point.session for point in points} == {2, 3}


def test_a_point_that_makes_a_later_read_untrue_is_never_taken() -> None:
    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    writer.attach(scope, 2)
    # Says the magnification is low: true only before the top-up.
    writer.read(scope, 3)

    points = _points(writer.log)

    assert points == {SlotPoint(3, boundaries(writer.log, PACK)[3][-1])}


def test_the_base_is_kept_whole_and_each_record_has_its_origin() -> None:
    base, _ = _one_version()

    challenge = _built(base)
    merged = challenge.merged_log.records
    origins = challenge.origins
    injected = _injected(challenge)

    assert len(origins) == len(merged)
    assert (
        tuple(
            record
            for record, origin in zip(merged, origins, strict=True)
            if origin.slot is None
        )
        == base.records
    )
    assert (
        tuple(
            record
            for record, origin in zip(merged, origins, strict=True)
            if origin.slot == Slot(SlotKind.UPDATE, 0)
        )
        == injected.records
    )
    assert not _ids(base.records) & _ids(injected.records)
    assert challenge.g_noisy.contains(fold_trace(base.records, PACK))


def test_the_merged_log_replays_clean_once_dated() -> None:
    base, _ = _one_version()

    for seed in range(SEEDS):
        challenge = _built(base, seed)

        # Placement replayed the merge before its dates were written; this
        # replays the log the challenge hands on.
        assert challenge.injection_log
        assert replay(challenge.merged_log, PACK) is None


def test_equal_inputs_give_equal_merged_logs_ids_included() -> None:
    base, _ = _one_version()
    again, _ = _one_version()

    for seed in range(SEEDS):
        first = _built(base, seed)
        second = _built(again, seed)

        assert first.injection_log
        assert first == second
