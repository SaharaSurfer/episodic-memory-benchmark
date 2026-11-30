from collections import Counter
from dataclasses import replace

from mbench.challenge.construction import (
    Challenge,
    FilterReason,
    NoCandidateLeft,
    Slot,
    SlotKind,
    construct_challenge,
)
from mbench.challenge.spec import Status
from mbench.core.records.commands import ConflictingDoubleDisclosureCommand
from mbench.core.records.log import Log, MutateEvent
from mbench.packs.loader import load
from mbench.packs.spec import LoadedPack
from tests.challenge.building import (
    CONFIG,
    NO_RESTARTS,
    ONE_VERSION,
    SEEDS,
    assert_even_shares,
    built,
    contests,
    refused,
)
from tests.challenge.writer import (
    CONDITION_CONTESTABLE,
    CONDITION_MOVES_APART,
    CONDITION_NARROW_CONTESTABLE,
    CONDITION_ONE_MOVE_LEFT,
    CONDITION_RETIRED_TWICE,
    CONDITION_UNREPAIRABLE,
    CONTESTABLE,
    CONTESTABLE_FOCAL_LENGTH,
    CONTESTABLE_SERIAL_PACK,
    MAGNIFICATION_ASKED,
    NARROW_MAGNIFICATION_ASKED,
    NOTICE,
    PLAIN_PACK,
    REFOCUSED_AFTER_INSTALL,
    REPAIRED_SOON_AFTER_INSTALL,
    SERIAL,
    Writer,
    asking_only,
    condition_backbone,
    focal_length_writer,
    magnification_backbone,
    serial_left_to_contest,
)
from tests.packs.base.behaviour import LOGBOOK
from tests.packs.base.pack import MAGNIFICATION, MIRROR_SIZE
from tests.packs.base.samplers import FOCAL_LENGTH
from tests.packs.base.values import NORTH, SERIALS, SOUTH

# The rules every conflict keeps (its one CONTEST is the pair's last touch,
# its values are new, its sources as weighty, gold their set) are properties
# in `test_properties`; these pin what a property can't state in general.

ONE_VERSION_CONFLICTING = replace(ONE_VERSION, status=Status.CONFLICTING)
TWO_VERSIONS_CONFLICTING = replace(ONE_VERSION_CONFLICTING, versions=2)

# Enough draws that an even share, three standard deviations wide, leaves
# out the skew the other order of drawing would give.
SHARE_SEEDS = 200
# The intent a contestable pack adds, the observatory's move at any time.
REFOCUSED_ANY_TIME = "observatory_refocus_telescope"


def _contest_command(
    challenge: Challenge,
) -> ConflictingDoubleDisclosureCommand:
    """The challenge's one conflicting double disclosure."""

    (command,) = (
        injection.accepted.command
        for injection in challenge.injection_log
        if isinstance(
            injection.accepted.command, ConflictingDoubleDisclosureCommand
        )
    )

    return command


def _conflicts(base: Log) -> list[Challenge]:
    """The conflicting challenges built on a magnification base, per seed."""

    return [
        built(
            base,
            ONE_VERSION_CONFLICTING,
            pack=MAGNIFICATION_ASKED,
            task_seed=seed,
        )
        for seed in range(SEEDS)
    ]


def test_a_conflict_takes_a_session_after_the_one_its_pair_is_read_in() -> None:
    base, scope = magnification_backbone(read_in=3)

    for challenge in _conflicts(base):
        (contest,) = contests(challenge, (scope, MAGNIFICATION))
        event = challenge.merged_log.records[contest]
        assert isinstance(event, MutateEvent)

        # Not later in session 3, after the READ: a later session.
        assert event.session > 3


def test_the_conflict_fills_one_double_disclosure_slot() -> None:
    base, _ = magnification_backbone()

    challenge = built(base, ONE_VERSION_CONFLICTING, pack=MAGNIFICATION_ASKED)

    assert [injection.slot for injection in challenge.injection_log] == [
        Slot(SlotKind.DOUBLE_DISCLOSURE, 0)
    ]
    assert challenge.report.used_slots == {SlotKind.DOUBLE_DISCLOSURE: 1}


def test_the_two_values_are_the_serials_no_version_or_later_holder_has() -> (
    None
):
    base, scope = serial_left_to_contest()

    # One version topped up to two, then the conflict on the two serials
    # left, whichever the top-up drew.
    challenges = [
        built(
            base,
            TWO_VERSIONS_CONFLICTING,
            pack=CONTESTABLE_SERIAL_PACK,
            task_seed=seed,
        )
        for seed in range(SEEDS)
    ]

    for challenge in challenges:
        command = _contest_command(challenge)
        _, top_up, _, _ = challenge.g_noisy.update_chain((scope, SERIAL))

        # Not S1, the install's, nor S5, which the other telescope holds.
        assert {command.a, command.b} == set(SERIALS[1:-1]) - {top_up.value}


def test_the_sources_are_as_weighty_in_either_order_but_no_one_speaker() -> (
    None
):
    base, _ = magnification_backbone()

    orders = Counter(
        _contest_command(challenge).sources for challenge in _conflicts(base)
    )

    # The logbook and the notice, both of authority 2, in each order; one
    # document may state both values. The stargazer alone has authority 1,
    # and a speaker giving two figures would read as a self-correction.
    assert set(orders) == {
        (LOGBOOK, LOGBOOK),
        (LOGBOOK, NOTICE),
        (NOTICE, LOGBOOK),
        (NOTICE, NOTICE),
    }


def _refused_for_conflict(base: Log, pack: LoadedPack) -> None:
    """Fail unless the base builds answerable but its conflict is refused."""

    # The cell's pair takes a challenge, so the conflict alone is refused.
    assert isinstance(
        construct_challenge(base, pack, CONFIG, ONE_VERSION, 0), Challenge
    )
    outcome = construct_challenge(
        base, pack, CONFIG, ONE_VERSION_CONFLICTING, 0
    )

    assert isinstance(outcome, NoCandidateLeft)
    # Every pair a question may ask, on an entity it may name.
    refusals = refused(outcome.report)
    unasked = refusals.pop(FilterReason.NOT_ASKABLE) + refusals.pop(
        FilterReason.NOT_NAMEABLE, 0
    )
    asked = outcome.report.candidates - unasked
    assert refusals == {FilterReason.NO_ROOM_FOR_CONFLICT: asked}


def test_a_pair_touched_in_the_last_session_has_no_room_for_a_conflict() -> (
    None
):
    base, _ = magnification_backbone(read_in=5, last=5)

    _refused_for_conflict(base, MAGNIFICATION_ASKED)


def test_a_holder_retired_after_its_last_write_has_no_room_for_a_conflict() -> (
    None
):
    # Sessions follow the READ, but the telescope is retired in its session.
    base, _ = magnification_backbone(read_in=2, retired=True)

    _refused_for_conflict(base, MAGNIFICATION_ASKED)


def test_a_pair_with_one_fresh_value_one_step_away_has_no_room() -> None:
    pack = load(asking_only(CONTESTABLE_FOCAL_LENGTH, FOCAL_LENGTH))
    writer = focal_length_writer(pack)
    writer.install(1)
    other = writer.install(1, SOUTH)
    for session in range(2, 6):
        writer.read(other, session)

    # From 600 mm a step reaches 700 mm alone.
    _refused_for_conflict(writer.log, pack)


def test_a_pair_whose_every_write_the_owner_states_has_no_room() -> None:
    # The plain pack: only the astronomer, its owner, refocuses a telescope.
    pack = load(asking_only(PLAIN_PACK, MAGNIFICATION))
    writer = Writer(pack)
    writer.install(1)
    other = writer.install(1, SOUTH)
    for session in range(2, 6):
        writer.read(other, session)

    _refused_for_conflict(writer.log, pack)


def test_a_once_relation_has_no_room_for_a_conflict() -> None:
    # No MUTATE writes a once relation, so this is the filter's unwritable
    # pair, as the row's unit test is; here it is found on a real pack.
    pack = load(asking_only(CONTESTABLE, MIRROR_SIZE))
    writer = Writer(pack)
    writer.install(1)
    other = writer.install(1, SOUTH)
    for session in range(2, 6):
        writer.read(other, session)

    _refused_for_conflict(writer.log, pack)


def test_a_status_conflict_reports_both_steps_it_mirrors() -> None:
    base, _ = condition_backbone(CONDITION_CONTESTABLE)

    for seed in range(SEEDS):
        challenge = built(
            base,
            ONE_VERSION_CONFLICTING,
            pack=CONDITION_CONTESTABLE,
            task_seed=seed,
        )
        (injection,) = challenge.injection_log
        first = injection.accepted.intent_step
        second = injection.second_mirrored
        assert first is not None
        assert second is not None

        # One step per move, each its move's by the event's initiator, as
        # the properties hold.
        assert challenge.report.mirrored == (first, second)


def test_a_status_with_one_move_the_owner_does_not_state_has_no_room() -> None:
    # From observing, only the owner states a repair, so no initiator the
    # owner doesn't speak for takes both moves.
    base, _ = condition_backbone(CONDITION_ONE_MOVE_LEFT)

    _refused_for_conflict(base, CONDITION_ONE_MOVE_LEFT)


def test_a_status_whose_two_moves_share_no_initiator_has_no_room() -> None:
    # The astronomer sends it for repair, the observatory retires it.
    base, _ = condition_backbone(CONDITION_MOVES_APART)

    _refused_for_conflict(base, CONDITION_MOVES_APART)


def test_a_status_move_its_gate_refuses_leaves_no_room() -> None:
    # A telescope with a refractor finder can't be sent for repair, so a
    # retirement is the one move left.
    base, _ = condition_backbone(CONDITION_UNREPAIRABLE)

    _refused_for_conflict(base, CONDITION_UNREPAIRABLE)


def test_two_moves_to_one_status_leave_no_room() -> None:
    # Retired or decommissioned, the telescope ends retired: one value.
    base, _ = condition_backbone(CONDITION_RETIRED_TWICE)

    _refused_for_conflict(base, CONDITION_RETIRED_TWICE)


def test_an_entity_touched_in_the_last_session_has_no_room_for_it() -> None:
    # The condition was last written at the install, but the telescope is
    # given a camera in the last session, which a sealed one couldn't take.
    base, _ = condition_backbone(CONDITION_CONTESTABLE, attached_in=5)

    _refused_for_conflict(base, CONDITION_CONTESTABLE)


def test_a_value_conflicts_mirrored_step_is_drawn_before_its_session() -> None:
    base, _ = magnification_backbone(pack=NARROW_MAGNIFICATION_ASKED)

    mirrored: Counter[str] = Counter()
    for seed in range(SHARE_SEEDS):
        challenge = built(
            base,
            ONE_VERSION_CONFLICTING,
            pack=NARROW_MAGNIFICATION_ASKED,
            task_seed=seed,
        )
        (injection,) = challenge.injection_log
        assert injection.accepted.intent_step is not None
        mirrored[injection.accepted.intent_step.intent] += 1

    # A refocus after an install may land only in sessions 2 and 3 of the
    # four, the other in any: drawn session first, the first would take a
    # quarter of the conflicts, not a half.
    assert_even_shares(
        mirrored, {REFOCUSED_AFTER_INSTALL.name, REFOCUSED_ANY_TIME}
    )


def test_a_status_conflicts_session_is_drawn_before_its_steps() -> None:
    base, _ = condition_backbone(CONDITION_NARROW_CONTESTABLE)

    sessions: Counter[int] = Counter()
    narrow = 0
    for seed in range(SHARE_SEEDS):
        challenge = built(
            base,
            ONE_VERSION_CONFLICTING,
            pack=CONDITION_NARROW_CONTESTABLE,
            task_seed=seed,
        )
        (injection,) = challenge.injection_log
        assert injection.accepted.intent_step is not None
        assert injection.second_mirrored is not None
        sessions[injection.point.session] += 1
        intents = {
            injection.accepted.intent_step.intent,
            injection.second_mirrored.intent,
        }
        narrow += REPAIRED_SOON_AFTER_INSTALL.name in intents

    # Its moves are mirrored once its values are drawn, at the point, so
    # each of sessions 2 to 5 is as likely, though a repair soon after an
    # install allows only 2 and 3; there it is still mirrored.
    assert_even_shares(sessions, {2, 3, 4, 5})
    assert narrow > 0


def _serial_read_in_four() -> Log:
    """A telescope with the first serial, read in session 4 of six."""

    writer = Writer(CONTESTABLE_SERIAL_PACK)
    scope = writer.install(1, NORTH, serial=SERIALS[0])
    other = writer.install(1, SOUTH, serial=SERIALS[-1])
    # The other telescope, with the last serial, is read in every later
    # session, the last too, so its serial is no conflict's target.
    for session in range(2, 7):
        writer.read(other, session)
        if session == 4:
            writer.read(scope, session)

    return writer.log


def test_a_top_up_leaves_its_conflict_a_session_after_it_and_the_read() -> None:
    base = _serial_read_in_four()

    for seed in range(SEEDS):
        # With no restart, the first attempt is the one built.
        challenge = built(
            base,
            TWO_VERSIONS_CONFLICTING,
            pack=CONTESTABLE_SERIAL_PACK,
            task_seed=seed,
            config=NO_RESTARTS,
        )
        top_up, contest = challenge.injection_log

        # The top-up follows the READ, which it would make untrue, but
        # never takes session 6, the last, which the conflict needs.
        assert (top_up.slot.kind, contest.slot.kind) == (
            SlotKind.UPDATE,
            SlotKind.DOUBLE_DISCLOSURE,
        )
        assert 4 <= top_up.point.session < contest.point.session
