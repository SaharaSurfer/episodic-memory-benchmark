from hypothesis import given

from mbench.core.legality.predicate import Refusal
from mbench.core.legality.replay import replay
from mbench.core.records.commands import MutateCommand, ReadCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import (
    AcceptedCommand,
    Disclosure,
    IntentStep,
    Log,
)
from mbench.packs.declared import (
    DisclosureStep,
    Each,
    EventStep,
    Existing,
    Intent,
    live,
    of,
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
    ASTRONOMER,
    ATTACH_CAMERA,
    CAMERA,
    INSTALL_TELESCOPE,
    MOUNTED_ON,
    OBSERVATORY,
    REFOCUS_TELESCOPE,
    TELESCOPE,
)
from tests.scenario.scripted import (
    UNIFORM_CONFIG,
    UNIFORM_KEYS,
    First,
    Wish,
    created,
    generate_in_band,
    uncapped,
)

SCOPES = "scopes"
CAMERAS = "cameras"
NEW_SCOPE = "new_scope"

REFOCUS_EACH = EventStep(
    REFOCUS_TELESCOPE, referent=SCOPES, initiator=ASTRONOMER.name
)
INSTALL_NEW = EventStep(
    INSTALL_TELESCOPE, creates=NEW_SCOPE, initiator=ASTRONOMER.name
)

# The astronomer refocuses every telescope in use, then installs another.
SERVICE_ALL = Intent(
    "service_all",
    roles={SCOPES: Each(TELESCOPE, where=live)},
    steps=(REFOCUS_EACH, INSTALL_NEW),
)

# The astronomer refocuses every telescope, retired or not.
REFOCUS_EVERY = Intent(
    "refocus_every", roles={SCOPES: Each(TELESCOPE)}, steps=(REFOCUS_EACH,)
)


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
# Only the cameras on the telescope bound.
INSPECT_MOUNTED = _inspect("inspect_mounted", Each(CAMERA, where=of(SCOPE)))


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


def test_a_step_over_an_each_role_runs_once_per_match_in_id_order() -> None:
    generated = generate_in_band(
        [INSTALL.name, INSTALL.name, SERVICE_ALL.name],
        uncapped(with_intents(SERVICE_ALL)),
        (6, 20),
        num_sessions=3,
    )

    # The two before the errand, not the one it installs.
    telescopes = _telescope_ids(generated.base_log)[:2]
    refocus_1, refocus_2, install = _of_intent(
        generated.base_log, SERVICE_ALL.name
    )
    refocuses = [refocus_1.command, refocus_2.command]

    # Installed out of id order, so the order below is the ids', not the log's.
    assert telescopes != sorted(telescopes)
    assert [
        (command.session, command.action_type, command.referent)
        for command in refocuses
        if isinstance(command, MutateCommand)
    ] == [(3, REFOCUS_TELESCOPE, telescope) for telescope in sorted(telescopes)]
    # One step group: the expanded step keeps its one step number.
    assert [refocus_1.intent_step, refocus_2.intent_step] == [
        IntentStep(SERVICE_ALL.name, step=0, instance=3)
    ] * 2
    assert install.command.session == 3
    assert install.intent_step == IntentStep(
        SERVICE_ALL.name, step=1, instance=3
    )


def test_a_step_over_an_each_role_binding_nothing_is_skipped() -> None:
    generated = generate_in_band(
        [SERVICE_ALL.name], uncapped(with_intents(SERVICE_ALL)), (6, 20)
    )

    (install,) = _of_intent(generated.base_log, SERVICE_ALL.name)

    assert install.intent_step == IntentStep(
        SERVICE_ALL.name, step=1, instance=1
    )


def test_a_refused_expanded_step_refuses_the_whole_candidate() -> None:
    pack = uncapped(with_intents(REFOCUS_EVERY, RETIRE_LIVE))
    installs = [INSTALL.name, INSTALL.name]
    # The ids the two installs draw, whatever is picked after them.
    installed = generate_in_band(installs, pack, (6, 7), num_sessions=4)
    first, last = sorted(_telescope_ids(installed.base_log))

    # The later telescope by id retired: the errand's refocus of the first
    # passes, then the last's is refused, so the errand is never offered.
    generated = generate_in_band(
        [*installs, (RETIRE_LIVE.name, (last,))],
        pack,
        (6, 7),
        num_sessions=4,
    )

    retired = 3
    offered = {
        offer.session
        for offer in generated.offers
        if any(c.intent == REFOCUS_EVERY.name for c in offer.legal)
    }

    assert sorted(_telescope_ids(generated.base_log)) == [first, last]
    assert retired in offered
    assert max(offered) == retired
    assert (REFOCUS_EVERY.name, str(Refusal.NOT_LIVE)) in (
        generated.report.refusals
    )
    assert _of_intent(generated.base_log, REFOCUS_EVERY.name) == []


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


def test_an_each_role_with_of_reads_only_the_bound_roles_entities() -> None:
    generated = generate_in_band(
        [*TWO_CAMERAS, First(INSPECT_MOUNTED.name)],
        uncapped(with_intents(INSPECT_MOUNTED)),
        (6, 7),
        num_sessions=4,
    )

    (scope,) = generated.chooser_log.picks[-1].chosen.binding
    (camera,) = [
        event
        for event in created(generated.base_log, ATTACH_CAMERA)
        if event.links[MOUNTED_ON] == scope
    ]
    (read,) = _of_intent(generated.base_log, INSPECT_MOUNTED.name)

    assert read.command == ReadCommand(
        session=4,
        initiator=OBSERVATORY.name,
        source=LOGBOOK,
        entity=camera.new_id,
    )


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
