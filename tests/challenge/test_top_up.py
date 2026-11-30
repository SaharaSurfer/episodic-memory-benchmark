from collections import Counter
from decimal import Decimal

import pytest

from mbench.challenge.construction import (
    Challenge,
    FilterReason,
    NoCandidateLeft,
    Slot,
    SlotKind,
    SlotPoint,
    construct_challenge,
)
from mbench.challenge.spec import ChallengeSpec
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
from tests.challenge.building import (
    CONFIG,
    FOUR_VERSIONS,
    NO_RESTARTS,
    ONE_VERSION,
    SEEDS,
    THREE_VERSIONS,
    TWO_VERSIONS,
    assert_even_shares,
    assert_shares,
    built,
    refused,
)
from tests.challenge.writer import (
    CONDITION_UNASKED,
    FOCAL_LENGTH_PACK,
    MAGNIFICATION_ASKED,
    PACK,
    REFOCUSED_AFTER_ATTACHING_MAGNIFICATION_ASKED,
    Writer,
    condition_unasked,
    focal_length_backbone,
    focal_length_writer,
    one_version_backbone,
    plain_intents,
)
from tests.packs.base.behaviour import (
    LOGBOOK,
    REPAIR_AND_RETURN,
    REPAIR_OR_RETIRE,
    SCOPE,
    SEND_FOR_REPAIR,
    refocused_after_attaching,
    unweighted,
)
from tests.packs.base.pack import (
    ASTRONOMER,
    CONDITION,
    MAGNIFICATION,
    MOUNT_CODE,
    OBSERVATORY,
    REFOCUS_TELESCOPE,
    REPAIR_TELESCOPE,
    RETIRE_TELESCOPE,
    TELESCOPE,
)
from tests.packs.base.samplers import FOCAL_LENGTH
from tests.packs.base.values import (
    EXTREME,
    HIGH,
    LOW,
    NORTH,
    REPAIRING,
    RETIRED,
    SOUTH,
    FocalLength,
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


# Enough draws to tell an eighth from a quarter, three deviations apart.
SET_SEEDS = 400


def _millimetres(*lengths: int) -> list[FocalLength]:
    """The focal lengths, in whole millimetres."""

    return [FocalLength(Decimal(length)) for length in lengths]


def _topped_up_to_four(base: Log) -> list[Challenge]:
    """The challenges built at four versions over the seeds."""

    # Each top-up keeps back a session for each one after it, so every seed
    # builds.
    return [
        built(base, FOUR_VERSIONS, pack=FOCAL_LENGTH_PACK, task_seed=seed)
        for seed in range(SEEDS)
    ]


def _topped_up_pair(challenge: Challenge) -> tuple[NodeId, str]:
    """The pair the challenge's top-ups write."""

    pairs = set()
    for injection in challenge.injection_log:
        (event, *_) = injection.accepted.records
        assert isinstance(event, MutateEvent)
        pairs |= {(event.referent, relation) for relation in event.writes}
    (pair,) = pairs

    return pair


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
        for injection in built(
            base, TWO_VERSIONS, pack=pack, task_seed=seed
        ).injection_log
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
    base, scope = one_version_backbone()

    challenge = built(base, TWO_VERSIONS, pack=CONDITION_UNASKED)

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

    golds = {
        built(
            writer.log,
            THREE_VERSIONS,
            pack=CONDITION_UNASKED,
            task_seed=seed,
        ).evaluation_key.gold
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
        challenge = built(writer.log, TWO_VERSIONS, task_seed=seed)
        if challenge.target_spec.selector.relation != CONDITION:
            continue
        command = _command(challenge)
        gold = challenge.evaluation_key.gold
        assert gold is not None
        assert not isinstance(gold, frozenset)

        assert command.action_type == found[gold]
        actions.add(command.action_type)

    assert actions == set(found.values())


def test_the_mirrored_step_is_logged_and_frames_the_injected_command() -> None:
    pack = condition_unasked(plain_intents(OBSERVATORY_REFOCUS))
    base, _ = one_version_backbone()

    framings: set[tuple[str, str | None]] = set()
    for seed in range(SEEDS):
        challenge = built(base, TWO_VERSIONS, pack=pack, task_seed=seed)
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

    intent_step = _injected(
        built(writer.log, TWO_VERSIONS, pack=CONDITION_UNASKED)
    ).intent_step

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


def test_a_point_in_the_session_that_wrote_the_pair_is_never_taken() -> None:
    base, _ = one_version_backbone()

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
    base, _ = one_version_backbone()

    challenge = built(base, TWO_VERSIONS, pack=CONDITION_UNASKED)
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


@pytest.mark.parametrize(("refits", "missing"), [((), 3), ((700,), 2)])
def test_a_pair_is_topped_up_to_four_in_a_slot_per_missing_version(
    refits: tuple[int, ...], missing: int
) -> None:
    base, scope = focal_length_backbone(*refits)

    for challenge in _topped_up_to_four(base):
        selector = challenge.target_spec.selector
        chain = challenge.g_noisy.update_chain((scope, FOCAL_LENGTH))

        # No other pair can hold four values in turn, the other telescope's
        # focal length having one point after its last read.
        assert selector.anchor.values[MOUNT_CODE] == NORTH
        assert selector.relation == FOCAL_LENGTH
        assert [node.value for node in chain] == _millimetres(
            600, 700, 800, 900
        )
        assert [injection.slot for injection in challenge.injection_log] == [
            Slot(SlotKind.UPDATE, index) for index in range(missing)
        ]
        assert challenge.report.used_slots == {SlotKind.UPDATE: missing}


def test_each_injected_value_differs_from_the_earlier_top_ups() -> None:
    base, _ = focal_length_backbone()

    for challenge in _topped_up_to_four(base):
        chain = challenge.g_noisy.update_chain(_topped_up_pair(challenge))
        values = [node.value for node in chain]

        # From 800 mm a step goes on to 900 mm or back to 700 mm, an earlier
        # top-up's, which only the avoid-list keeps out.
        assert len(set(values)) == len(values) == 4


# Per intent sending a telescope for repair, whether a step follows that one.
LEAVES_STEPS_AFTER_ITS_REPAIR = {
    SEND_FOR_REPAIR.name: False,
    REPAIR_AND_RETURN.name: True,
    REPAIR_OR_RETIRE.name: True,
}


def test_a_top_up_mirroring_a_step_with_steps_after_it_is_unfinished() -> None:
    writer = Writer()
    scope = writer.install(1)
    writer.attach(scope, 2)

    seen = set()
    # More seeds than elsewhere: few draw a repair, and a refused point
    # draws its mirrored step again.
    for seed in range(100):
        challenge = built(writer.log, TWO_VERSIONS, task_seed=seed)
        if challenge.evaluation_key.gold != REPAIRING:
            continue
        intent_step = _injected(challenge).intent_step
        assert intent_step is not None
        assert intent_step.step == 0
        unfinished = LEAVES_STEPS_AFTER_ITS_REPAIR[intent_step.intent]

        assert challenge.report.unfinished_arcs == (
            (intent_step,) if unfinished else ()
        )
        seen.add(unfinished)

    assert seen == {True, False}


def test_a_top_up_never_mirrors_a_step_after_one_on_another_entity() -> None:
    # The astronomer refocuses a telescope only after mounting a camera on
    # it; the observatory refocuses one on its own.
    pack = condition_unasked(
        unweighted(refocused_after_attaching(OBSERVATORY_REFOCUS))
    )
    base, _ = one_version_backbone()

    mirrored = set()
    for seed in range(SEEDS):
        challenge = built(base, TWO_VERSIONS, pack=pack, task_seed=seed)
        intent_step = _injected(challenge).intent_step
        assert intent_step is not None
        mirrored.add(intent_step.intent)

    # Injected alone, the astronomer's refocus would come with no camera.
    assert mirrored == {OBSERVATORY_REFOCUS.name}


def test_a_pair_no_injected_mutate_may_write_has_no_candidate() -> None:
    pack = REFOCUSED_AFTER_ATTACHING_MAGNIFICATION_ASKED
    writer = Writer()
    writer.install(1)
    other = writer.install(1, SOUTH)
    # Later sessions read the other telescope, so they pin no top-up.
    for session in range(2, 6):
        writer.read(other, session)

    outcome = construct_challenge(writer.log, pack, CONFIG, TWO_VERSIONS, 0)

    # Only a refocus writes the magnification, and the backbone refocuses
    # only a telescope just given a camera: no top-up may mirror it.
    assert isinstance(outcome, NoCandidateLeft)
    # Both telescopes' magnifications, each one version short.
    assert refused(outcome.report)[FilterReason.NO_ROOM_FOR_VERSIONS] == 2
    # The pair meeting the cell needs no top-up, and with the refocus
    # injectable the same log takes one.
    built(writer.log, ONE_VERSION, pack=pack)
    built(writer.log, TWO_VERSIONS, pack=MAGNIFICATION_ASKED)


def _later_sessions(later: int) -> tuple[Log, NodeId]:
    """A telescope at 600 mm, then sessions that read only another one."""

    writer = focal_length_writer()
    scope = writer.install(1)
    other = writer.install(1, SOUTH)
    # No READ pins a top-up of the first telescope, and the other's focal
    # length could take one only after the last of them.
    for session in range(2, 2 + later):
        writer.read(other, session)

    return writer.log, scope


def _top_up_sessions(challenge: Challenge) -> tuple[int, ...]:
    """The sessions the challenge's top-ups took, in placement order."""

    return tuple(
        injection.point.session
        for injection in challenge.injection_log
        if injection.slot.kind is SlotKind.UPDATE and injection.decoy is None
    )


def _topped_up_without_restarts(
    base: Log, spec: ChallengeSpec, task_seed: int
) -> tuple[int, ...]:
    """The sessions the top-ups took on the first attempt, the only one."""

    # Other pairs drawn before the target may be given up: the other
    # telescope's focal length, which its READs pin.
    challenge = built(
        base,
        spec,
        pack=FOCAL_LENGTH_PACK,
        task_seed=task_seed,
        config=NO_RESTARTS,
    )

    return _top_up_sessions(challenge)


def test_a_pair_with_just_the_room_it_needs_is_built_on_the_first_attempt() -> (
    None
):
    base, scope = _later_sessions(3)

    for seed in range(SEEDS):
        # With no restart, a target placed is placed on its first attempt;
        # other pairs drawn before it may be given up.
        challenge = built(
            base,
            FOUR_VERSIONS,
            pack=FOCAL_LENGTH_PACK,
            task_seed=seed,
            config=NO_RESTARTS,
        )

        # Three top-ups in three sessions: each keeps the later ones back.
        assert len(challenge.g_noisy.update_chain((scope, FOCAL_LENGTH))) == 4
        assert _top_up_sessions(challenge) == (2, 3, 4)


def test_a_lone_top_up_keeps_nothing_back() -> None:
    base, _ = _later_sessions(4)

    drawn: Counter[int] = Counter()
    for seed in range(SEEDS):
        (session,) = _topped_up_without_restarts(base, TWO_VERSIONS, seed)
        drawn[session] += 1

    # No write follows it, so it is even over every later session, the
    # last too.
    assert_even_shares(drawn, {2, 3, 4, 5})


def test_each_top_up_is_uniform_among_the_sessions_left_to_it() -> None:
    base, _ = _later_sessions(4)

    drawn = Counter(
        _topped_up_without_restarts(base, FOUR_VERSIONS, seed)
        for seed in range(SET_SEEDS)
    )

    # Three top-ups over sessions 2 to 5. The first takes 2 or 3, keeping
    # two back; after 2 the second takes 3 or 4, after 3 only 4; the third
    # any session left. So the sets are not drawn uniformly, a quarter
    # each, but a first top-up in session 3 fixes the other two.
    assert_shares(
        drawn, {(2, 3, 4): 1, (2, 3, 5): 1, (2, 4, 5): 2, (3, 4, 5): 4}
    )
