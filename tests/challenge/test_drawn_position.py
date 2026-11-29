from dataclasses import replace
from decimal import Decimal
from functools import cache

from mbench.challenge.construction import (
    Challenge,
    construct_challenge,
)
from mbench.challenge.draw import (
    DatedPosition,
    EvidencePosition,
)
from mbench.challenge.spec import ChallengeSpec, Mode
from mbench.core.records.log import Log
from mbench.core.values.protocol import ValueClass
from tests.challenge.building import CONFIG, THREE_VERSIONS, TWO_VERSIONS
from tests.challenge.writer import FAR_FOCAL_LENGTH_PACK, focal_length_writer
from tests.packs.base.pack import MOUNT_CODE
from tests.packs.base.samplers import FOCAL_LENGTH
from tests.packs.base.values import FarMountCode, FocalLength

DATED_TWO = replace(TWO_VERSIONS, mode=Mode.DATED)
DATED_THREE = replace(THREE_VERSIONS, mode=Mode.DATED)
# Task seeds the dated draw is gathered over: about half ask the first.
SEEDS = 800
# The early telescope's, then the eight late ones'.
MOUNTS = tuple(map(FarMountCode, sorted(FarMountCode.MEMBERS)))


@cache
def _early_and_late() -> Log:
    """Nine telescopes over nine sessions, each refitted once.

    The first is installed in session 1, in the first third; the other eight
    in session 7, in the last. All are refitted in the last third, so every
    focal length holds the two versions the cell asks and none is topped up.
    """

    writer = focal_length_writer(FAR_FOCAL_LENGTH_PACK)
    early, *late = MOUNTS
    first = writer.install(1, early)
    others = [writer.install(7, mount) for mount in late]

    writer.refit(first, 8, FocalLength(Decimal(700)))
    for other in others:
        writer.refit(other, 9, FocalLength(Decimal(700)))

    return writer.log


@cache
def _room_for_a_top_up() -> Log:
    """Nine telescopes refitted once in the last third, then two sessions.

    The first is installed in session 1, of twelve, in the first third; the
    other eight in session 9, in the last. A camera fills the two sessions
    after the last refit without reading any telescope, so each focal
    length can take a third version there.
    """

    writer = focal_length_writer(FAR_FOCAL_LENGTH_PACK)
    early, *late = MOUNTS
    first = writer.install(1, early)
    others = [writer.install(9, mount) for mount in late]

    writer.refit(first, 9, FocalLength(Decimal(700)))
    for other in others:
        writer.refit(other, 10, FocalLength(Decimal(700)))

    camera = writer.attach(first, 11)
    writer.read(camera, 12)

    return writer.log


def _challenge(base: Log, spec: ChallengeSpec, seed: int) -> Challenge:
    """The challenge built on the base log at the seed."""

    challenge = construct_challenge(
        base, FAR_FOCAL_LENGTH_PACK, CONFIG, spec, seed
    )
    assert isinstance(challenge, Challenge)

    return challenge


def _built(spec: ChallengeSpec, seed: int) -> Challenge:
    """The challenge built at the seed on nine telescopes, none topped up."""

    challenge = _challenge(_early_and_late(), spec, seed)
    assert challenge.injection_log == ()

    return challenge


def _mount(challenge: Challenge) -> ValueClass:
    """The mount code the built challenge's question names its telescope by."""

    return challenge.target_spec.selector.anchor.values[MOUNT_CODE]


def _position(challenge: Challenge) -> EvidencePosition:
    """The third the built challenge's gold is in, as its report reads it."""

    stratum = challenge.report.stratum
    assert stratum is not None
    assert stratum.relation == FOCAL_LENGTH

    return stratum.position


def test_a_dated_draw_balances_on_the_third_of_the_version_asked() -> None:
    asking_first = [
        challenge
        for seed in range(SEEDS)
        if (challenge := _built(DATED_TWO, seed)).report.dated_position
        is DatedPosition.FIRST
    ]
    # About half ask the first, enough for the share below.
    assert len(asking_first) > 300

    # Asking the first version, only the early telescope's is in the first
    # third; it is one stratum of two, where reading the latest version
    # would make it one candidate of nine.
    early = sum(
        _position(challenge) is EvidencePosition.FIRST
        for challenge in asking_first
    )
    assert 0.4 <= early / len(asking_first) <= 0.6


def test_a_latest_draw_is_the_draw_before_the_version_asked() -> None:
    # The targets the draw gave per seed before it read the version asked,
    # checked against that code: every candidate's latest focal length is
    # in the last third, so one stratum holds all nine. Reading the early
    # telescope's first version would set it apart, and change the order.
    expected = ("F6", "I9", "H8", "C3", "D4", "G7", "I9", "G7")

    for seed, mount in enumerate(expected):
        assert _mount(_built(TWO_VERSIONS, seed)) == FarMountCode(mount)


def test_a_top_up_s_version_is_drawn_by_the_latest_backbone_value() -> None:
    asking_last = [
        challenge
        for seed in range(SEEDS)
        if (
            challenge := _challenge(_room_for_a_top_up(), DATED_THREE, seed)
        ).report.dated_position
        is DatedPosition.LAST
    ]
    # About a third ask the last, enough for the share below.
    assert len(asking_last) > 200

    # The last version is a top-up's, so every telescope stands in its
    # latest refit's third, the last: the early telescope is one candidate
    # of nine. Its first version's third would make it one stratum of two.
    early = sum(_mount(challenge) == MOUNTS[0] for challenge in asking_last)
    assert early / len(asking_last) < 0.25
