from hypothesis import given

from mbench.core.legality.replay import replay
from mbench.core.records.commands import MutateCommand, ReadCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import (
    AcceptedCommand,
    Disclosure,
    Log,
)
from mbench.packs.declared import (
    DisclosureStep,
    Each,
    Existing,
    Intent,
)
from mbench.packs.loader import load
from mbench.scenario.choosers import Uniform
from mbench.scenario.generate import generate
from mbench.scenario.key import ScenarioKey
from tests.packs.base.behaviour import (
    ATTACH,
    INSTALL,
    LOGBOOK,
    RETIRE_LIVE,
    SCOPE,
    with_intents,
)
from tests.packs.base.pack import (
    ATTACH_CAMERA,
    CAMERA,
    INSTALL_TELESCOPE,
    OBSERVATORY,
    TELESCOPE,
)
from tests.scenario.fixtures import SERVICE_ALL
from tests.scenario.scripted import (
    UNIFORM_CONFIG,
    UNIFORM_KEYS,
    First,
    Wish,
    created,
    generate_in_band,
    uncapped,
)

CAMERAS = "cameras"


def _inspect(name: str, cameras: Each) -> Intent:
    """The observatory reads each camera the role binds, beside a telescope."""

    return Intent(
        name,
        roles={SCOPE: Existing(TELESCOPE), CAMERAS: cameras},
        steps=(
            DisclosureStep(CAMERAS, initiator=OBSERVATORY.name, source=LOGBOOK),
        ),
    )


# Every camera, whichever telescope the errand is bound to.
INSPECT_ALL = _inspect("inspect_all", Each(CAMERA))


def _of_intent(base_log: Log, intent: str) -> list[AcceptedCommand]:
    """The accepted commands the intent produced, in log order."""

    return [
        accepted
        for accepted in base_log.accepted
        if accepted.intent_step is not None
        and accepted.intent_step.intent == intent
    ]


def _telescope_ids(base_log: Log) -> list[NodeId]:
    """The installed telescopes' ids, in log order."""

    return [event.new_id for event in created(base_log, INSTALL_TELESCOPE)]


# A script giving two telescopes, then a camera on each.
TWO_CAMERAS: tuple[Wish, ...] = (
    INSTALL.name,
    INSTALL.name,
    First(ATTACH.name),
    First(ATTACH.name),
)


def test_each_matches_do_not_multiply_the_candidates() -> None:
    generated = generate_in_band(
        [*TWO_CAMERAS, First(INSPECT_ALL.name)],
        uncapped(with_intents(INSPECT_ALL)),
        (6, 7),
        num_sessions=4,
    )

    telescopes = _telescope_ids(generated.base_log)
    cameras = [
        event.new_id for event in created(generated.base_log, ATTACH_CAMERA)
    ]
    offer = next(offer for offer in generated.offers if offer.session == 4)
    inspections = [c for c in offer.legal if c.intent == INSPECT_ALL.name]
    reads = _of_intent(generated.base_log, INSPECT_ALL.name)

    # One per telescope, each reading both cameras.
    assert sorted(c.binding for c in inspections) == sorted(
        (telescope,) for telescope in telescopes
    )
    assert [
        read.command.entity
        for read in reads
        if isinstance(read.command, ReadCommand)
    ] == sorted(cameras)
    said = sum(
        isinstance(record, Disclosure)
        for read in reads
        for record in read.records
    )
    assert [c.disclosures for c in inspections] == [said, said]


WITH_SERVICE = load(with_intents(SERVICE_ALL, RETIRE_LIVE))


@given(key=UNIFORM_KEYS)
def test_expanded_steps_run_in_id_order_and_replay_clean(
    key: ScenarioKey,
) -> None:
    base_log, _, _ = generate(key, WITH_SERVICE, UNIFORM_CONFIG, Uniform())

    for intent_step in {
        accepted.intent_step
        for accepted in _of_intent(base_log, SERVICE_ALL.name)
    }:
        referents = [
            accepted.command.referent
            for accepted in base_log.accepted
            if accepted.intent_step == intent_step
            and isinstance(accepted.command, MutateCommand)
        ]
        assert referents == sorted(set(referents))
    assert replay(base_log, WITH_SERVICE) is None
