from collections import Counter
from dataclasses import replace

from mbench.challenge.construction import (
    Challenge,
    NearEditFailure,
    NoCandidateLeft,
    PlacementRefusal,
    SlotKind,
    construct_challenge,
)
from mbench.core.dates import DateConstraint, log_constraints
from mbench.core.records.commands import InitCommand, MutateCommand
from mbench.core.records.log import AcceptedCommand, InitEvent, IntentStep
from mbench.core.regeneration_log import Level
from tests.challenge.building import (
    NO_LURE_UPDATES,
    ONE_VERSION,
    built,
    init_slots,
)
from tests.challenge.writer import (
    DECIDED_AFTER_INSTALL,
    INSTALL_AND_DECIDE,
    INSTALL_REPAIR_AND_RETURN,
    INSTALLED_WITH_A_CAMERA,
    REPAIRED_AFTER_INSTALL,
    RETURNED_AFTER_INSTALL,
    Writer,
    no_lookalike_backbone,
)
from tests.packs.base.behaviour import INSTALL_AND_ATTACH, LOGBOOK
from tests.packs.base.pack import (
    ATTACH_CAMERA,
    INSTALL_TELESCOPE,
    MAGNIFICATION,
    MOUNTED_ON,
    OBSERVATORY,
    REFOCUS_TELESCOPE,
    REPAIR_TELESCOPE,
    RETURN_TELESCOPE,
)
from tests.packs.base.values import A1, C9, LOW

ONE_LURE = replace(ONE_VERSION, lures=1)

# Enough for the share of a weighted draw to show.
DRAWS = 80


def _action_type(accepted: AcceptedCommand) -> str:
    """The ActionType of an injected event."""

    command = accepted.command
    assert isinstance(command, InitCommand | MutateCommand)

    return command.action_type


def _tail_drawn(challenge: Challenge) -> str:
    """The ActionType of the lure's one tail step."""

    lure, tail = challenge.injection_log
    assert _action_type(lure.accepted) == INSTALL_TELESCOPE

    return _action_type(tail.accepted)


def _no_slot_left(outcome: Challenge | NoCandidateLeft) -> int:
    """How many of the construction's near edits ran out of slots."""

    return sum(
        retry.level is Level.BINDING
        and retry.reason is NearEditFailure.NO_SLOT_LEFT
        for retry in outcome.report.retries
    )


def test_a_lure_whose_install_forces_a_camera_gets_the_camera() -> None:
    base, _ = no_lookalike_backbone(INSTALLED_WITH_A_CAMERA)
    sessions = max(base.sessions)
    tailed = 0

    for task_seed in range(DRAWS):
        challenge = built(
            base,
            ONE_LURE,
            pack=INSTALLED_WITH_A_CAMERA,
            task_seed=task_seed,
            config=NO_LURE_UPDATES,
        )

        lure, *tail = challenge.injection_log
        made = lure.point.session
        (event, *_) = lure.accepted.records
        assert isinstance(event, InitEvent)
        assert lure.accepted.intent_step is not None
        instance = lure.accepted.intent_step.instance
        assert lure.accepted.intent_step == IntentStep(
            INSTALL_AND_ATTACH.name, 0, instance
        )
        # A window running past the last session may leave the arc undone,
        # as the backbone's would be.
        if made + 1 > sessions:
            assert tail == []
            continue
        tailed += 1

        (camera,) = tail
        command = camera.accepted.command
        assert isinstance(command, InitCommand)
        # The step it mirrors, whole: its ActionType, links and framing.
        assert command.action_type == ATTACH_CAMERA
        assert command.links == {MOUNTED_ON: event.new_id}
        assert (command.initiator, command.source) == (
            OBSERVATORY.name,
            LOGBOOK,
        )
        assert camera.accepted.intent_step == IntentStep(
            INSTALL_AND_ATTACH.name, 1, instance
        )
        # Within its window from the install.
        assert made + 1 <= camera.point.session <= made + 2
        assert camera.slot.kind is SlotKind.INIT
        assert challenge.report.used_slots[SlotKind.INIT] == 2
        assert challenge.report.mirrored == (
            lure.accepted.intent_step,
            camera.accepted.intent_step,
        )

        # The ETA joins the merged log's bounds, which the dates must meet.
        eta = DateConstraint(made, camera.point.session, lower=1, upper=7)
        log = challenge.merged_log
        assert eta in log_constraints(log, INSTALLED_WITH_A_CAMERA)

    assert tailed > DRAWS / 2


def test_a_tails_windows_count_each_from_the_group_before() -> None:
    # Room for the install, its repair and the repair's return.
    base, _ = no_lookalike_backbone(REPAIRED_AFTER_INSTALL, last=8)
    sessions = max(base.sessions)
    past_the_installs_window = 0

    for task_seed in range(DRAWS):
        challenge = built(
            base,
            ONE_LURE,
            pack=REPAIRED_AFTER_INSTALL,
            task_seed=task_seed,
            config=NO_LURE_UPDATES,
        )

        steps = [
            injection.accepted.intent_step
            for injection in challenge.injection_log
        ]
        (lure, *_) = steps
        assert lure is not None
        # The tail in order, in the lure's instance, cut only where a window
        # lies wholly past the last session.
        assert steps == [
            IntentStep(INSTALL_REPAIR_AND_RETURN.name, number, lure.instance)
            for number in range(len(steps))
        ]
        ran = [injection.point.session for injection in challenge.injection_log]
        if len(ran) < 3:
            assert ran[-1] + 1 > sessions
        assert [
            _action_type(injection.accepted)
            for injection in challenge.injection_log
        ] == [INSTALL_TELESCOPE, REPAIR_TELESCOPE, RETURN_TELESCOPE][: len(ran)]

        for before, after in zip(ran, ran[1:], strict=False):
            assert before + 1 <= after <= before + 2
        if len(ran) == 3 and ran[2] > ran[0] + 2:
            past_the_installs_window += 1

    # The return counts from the repair, so may fall past the install's
    # window.
    assert past_the_installs_window > 0


def test_a_tail_refused_at_every_point_moves_its_lure_on() -> None:
    # The forced return never passes, so a lure goes only where its window
    # lies wholly past the last session.
    base, _ = no_lookalike_backbone(RETURNED_AFTER_INSTALL)
    last = max(base.sessions)
    refused = 0

    for task_seed in range(DRAWS):
        challenge = built(
            base,
            ONE_LURE,
            pack=RETURNED_AFTER_INSTALL,
            task_seed=task_seed,
            config=NO_LURE_UPDATES,
        )

        (lure,) = challenge.injection_log
        assert lure.point.session == last
        # Each point the tail is refused at is a session-level retry.
        refused += sum(
            retry.level is Level.SESSION
            and retry.reason is PlacementRefusal.PREDICATE
            for retry in challenge.report.retries
        )

    assert refused > 0


def test_a_tails_one_of_is_drawn_by_weight_among_alternatives_that_pass() -> (
    None
):
    base, _ = no_lookalike_backbone(DECIDED_AFTER_INSTALL)
    drawn: Counter[str] = Counter()

    for task_seed in range(DRAWS):
        challenge = built(
            base,
            ONE_LURE,
            pack=DECIDED_AFTER_INSTALL,
            task_seed=task_seed,
            config=NO_LURE_UPDATES,
        )
        if len(challenge.injection_log) == 1:
            continue
        drawn[_tail_drawn(challenge)] += 1

        _, tail = challenge.injection_log
        assert tail.accepted.intent_step is not None
        assert tail.accepted.intent_step.intent == INSTALL_AND_DECIDE.name
        assert tail.accepted.intent_step.step == 1

    # The return from repair never passes; the others go 3 to 1.
    assert drawn.total() > DRAWS / 2
    assert set(drawn) == {REFOCUS_TELESCOPE, ATTACH_CAMERA}
    share = drawn[REFOCUS_TELESCOPE] / drawn.total()
    assert 0.6 < share < 0.9


def test_a_tails_refocus_of_its_lure_keeps_off_the_held_values() -> None:
    base, scope = no_lookalike_backbone(DECIDED_AFTER_INSTALL)
    refocused = 0

    for task_seed in range(DRAWS):
        challenge = built(
            base,
            ONE_LURE,
            pack=DECIDED_AFTER_INSTALL,
            task_seed=task_seed,
            config=NO_LURE_UPDATES,
        )
        if len(challenge.injection_log) == 1:
            continue
        lure, tail = challenge.injection_log
        command = tail.accepted.command
        if not isinstance(command, MutateCommand):
            continue
        refocused += 1

        (event, *_) = lure.accepted.records
        assert isinstance(event, InitEvent)
        assert command.referent == event.new_id != scope
        assert tail.slot.kind is SlotKind.UPDATE
        assert challenge.report.used_slots[SlotKind.UPDATE] == 1
        # The target holds low, which the lure takes at no point, so it
        # stays a lure.
        chain = challenge.g_noisy.update_chain((event.new_id, MAGNIFICATION))
        assert LOW not in {node.value for node in chain}

    assert refocused > DRAWS / 4


def test_a_tail_needing_a_slot_none_is_left_of_fails_the_edit() -> None:
    base, _ = no_lookalike_backbone(INSTALLED_WITH_A_CAMERA)
    last = max(base.sessions)
    failed = 0

    # The lure takes the one INIT slot, and its camera finds none.
    for task_seed in range(DRAWS):
        outcome = construct_challenge(
            base, INSTALLED_WITH_A_CAMERA, init_slots(1), ONE_LURE, task_seed
        )

        binding = [
            retry.reason
            for retry in outcome.report.retries
            if retry.level is Level.BINDING
        ]
        assert set(binding) <= {NearEditFailure.NO_SLOT_LEFT}
        if isinstance(outcome, NoCandidateLeft):
            # Every near edit tried ran out.
            assert binding
            failed += 1
            continue
        # Only a lure whose camera's window lies past the last session,
        # which leaves the arc undone, needs no second slot.
        (lure,) = outcome.injection_log
        assert lure.point.session == last

    assert failed > 0
    built(base, ONE_LURE, pack=INSTALLED_WITH_A_CAMERA, config=init_slots(2))


def test_slots_are_checked_after_the_draw_so_it_keeps_its_weights() -> None:
    base, _ = no_lookalike_backbone(DECIDED_AFTER_INSTALL)
    config = init_slots(1)
    tries: Counter[str] = Counter()

    for task_seed in range(DRAWS):
        outcome = construct_challenge(
            base, DECIDED_AFTER_INSTALL, config, ONE_LURE, task_seed
        )

        # A drawn camera, which finds no INIT slot left, fails its edit.
        tries[ATTACH_CAMERA] += _no_slot_left(outcome)
        if isinstance(outcome, Challenge) and len(outcome.injection_log) > 1:
            tries[_tail_drawn(outcome)] += 1
            assert outcome.report.used_slots[SlotKind.INIT] == 1

    # Drawn about one time in four, as with slots to spare.
    share = tries[ATTACH_CAMERA] / tries.total()
    assert 0.1 < share < 0.4


def test_a_lure_in_the_last_session_leaves_its_arc_undone() -> None:
    # One session, so the camera's window lies wholly past it.
    writer = Writer(INSTALLED_WITH_A_CAMERA)
    writer.install(1, A1, magnification=LOW)
    writer.install(1, C9, magnification=LOW)

    challenge = built(
        writer.log,
        ONE_LURE,
        pack=INSTALLED_WITH_A_CAMERA,
        config=NO_LURE_UPDATES,
    )

    (lure,) = challenge.injection_log
    assert _action_type(lure.accepted) == INSTALL_TELESCOPE
