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
    ONE_VERSION,
    SEEDS,
    built,
    built_unless_placement_ran_out,
    contests,
)
from tests.challenge.writer import (
    CONTESTABLE,
    CONTESTABLE_FOCAL_LENGTH,
    CONTESTABLE_SERIAL_PACK,
    MAGNIFICATION_ASKED,
    NOTICE,
    SERIAL,
    Writer,
    asking_only,
    focal_length_writer,
    magnification_backbone,
    serial_left_to_contest,
)
from tests.packs.base.behaviour import LOGBOOK, SYNTHETIC_PACK
from tests.packs.base.pack import MAGNIFICATION, MIRROR_SIZE
from tests.packs.base.samplers import FOCAL_LENGTH
from tests.packs.base.values import SERIALS, SOUTH

# The rules every conflict keeps (its one CONTEST is the pair's last touch,
# its values are new, its sources as weighty, gold their set) are properties
# in `test_properties`; these pin what a property can't state in general.

ONE_VERSION_CONFLICTING = replace(ONE_VERSION, status=Status.CONFLICTING)
TWO_VERSIONS_CONFLICTING = replace(ONE_VERSION_CONFLICTING, versions=2)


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
        challenge
        for seed in range(SEEDS)
        if (
            challenge := built_unless_placement_ran_out(
                base,
                TWO_VERSIONS_CONFLICTING,
                pack=CONTESTABLE_SERIAL_PACK,
                task_seed=seed,
            )
        )
        is not None
    ]

    assert challenges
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
    # Every pair a question may ask.
    refusals = dict(outcome.report.refusals)
    asked = outcome.report.candidates - refusals.pop(FilterReason.NOT_ASKABLE)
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
    pack = load(asking_only(SYNTHETIC_PACK, MAGNIFICATION))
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
