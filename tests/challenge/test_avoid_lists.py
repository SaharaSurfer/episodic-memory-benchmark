from mbench.challenge.construction import (
    Challenge,
    NoCandidateLeft,
    PlacementRefusal,
    construct_challenge,
)
from mbench.core.records.commands import MutateCommand
from mbench.core.values.protocol import ValueClass
from tests.challenge.building import (
    FOUR_VERSIONS,
    NO_RESTARTS,
    SEEDS,
    THREE_VERSIONS,
    TWO_VERSIONS,
    built,
)
from tests.challenge.writer import SERIAL_PACK, Writer, serial_backbone
from tests.packs.base.values import NORTH, SERIALS

S1, S2, S3, S4, S5 = SERIALS


def _injected(challenge: Challenge) -> list[ValueClass]:
    """The values the challenge's top-ups wrote, in placement order."""

    values = []
    for injection in challenge.injection_log:
        command = injection.accepted.command
        assert isinstance(command, MutateCommand)
        assert command.value is not None
        values.append(command.value)

    return values


def test_a_top_up_never_tries_a_serial_a_later_install_holds() -> None:
    base = serial_backbone((), (S3,))

    for seed in range(SEEDS):
        challenge = built(base, TWO_VERSIONS, pack=SERIAL_PACK, task_seed=seed)

        # The replay keeps S3 out of the challenge with or without the
        # avoid-list; the avoid-list keeps a top-up from trying it.
        refusals = challenge.report.placement_refusals
        assert PlacementRefusal.DOWNSTREAM_REPLAY not in refusals, refusals


def test_a_top_up_never_redraws_a_serial_the_pair_held() -> None:
    writer = Writer(SERIAL_PACK)
    scope = writer.install(1, NORTH, serial=S1)
    writer.renumber(scope, 2, S2)
    # A top-up may follow the read, and nothing else holds a serial.
    writer.read(scope, 3)

    for seed in range(SEEDS):
        challenge = built(
            writer.log, THREE_VERSIONS, pack=SERIAL_PACK, task_seed=seed
        )

        # S1 is free again once renumbered: only `Fresh` keeps it out.
        injected = _injected(challenge)
        assert injected
        assert not {S1, S2} & set(injected), injected


def test_a_pair_with_no_serial_left_off_the_list_refuses_its_one_try() -> None:
    # At the start of the installs' session, every serial is on the pair or
    # held after; past either install, the one drawn is taken.
    base = serial_backbone((S2, S4), (S3, S5))

    for seed in range(SEEDS):
        outcome = construct_challenge(
            base, SERIAL_PACK, NO_RESTARTS, FOUR_VERSIONS, seed
        )

        assert isinstance(outcome, NoCandidateLeft), outcome
        # One point has an empty list, so one refusal: no redraw loop.
        refusals = outcome.report.placement_refusals
        assert refusals[PlacementRefusal.EXCLUSION_LIST_EMPTY] == 1, refusals
