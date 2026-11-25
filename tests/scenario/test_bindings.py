from collections import Counter
from collections.abc import Iterable

from mbench.config import BenchmarkConfig, Grid, Tiers
from mbench.core.folds.registry import Entry, Registry, Stamped
from mbench.core.records.frozen import freeze
from mbench.core.records.ids import NodeId
from mbench.core.records.log import InitEvent, Log
from mbench.core.values.contested import Contested, WorldValue
from mbench.packs.declared import ANY, EventStep, Existing, Intent, live, of
from mbench.packs.loader import load
from mbench.packs.spec import LoadedPack
from mbench.scenario.choosers import Binding, Uniform
from mbench.scenario.generate import generate
from mbench.scenario.intents import bindings
from mbench.scenario.key import ScenarioKey
from tests.packs.base.behaviour import (
    ATTACH,
    CAMERA_ROLE,
    INSTALL,
    LOGBOOK,
    SCOPE,
    with_intents,
)
from tests.packs.base.pack import (
    ASTRONOMER,
    ATTACH_CAMERA,
    CAMERA,
    CONDITION,
    INSTALL_TELESCOPE,
    MOUNTED_ON,
    OBSERVATORY,
    REFOCUS_TELESCOPE,
    RETIRE_TELESCOPE,
    TELESCOPE,
)
from tests.packs.base.values import OBSERVING, RETIRED
from tests.scenario.scripted import (
    First,
    Generated,
    Offer,
    Recording,
    Wish,
    generate_scripted,
)

OTHER = "other"

REFOCUS_STEP = EventStep(
    REFOCUS_TELESCOPE, referent=SCOPE, initiator=ASTRONOMER.name
)

# The observatory retires a telescope still in use.
RETIRE_LIVE = Intent(
    "retire_live",
    roles={SCOPE: Existing(TELESCOPE, where=live)},
    steps=(
        EventStep(
            RETIRE_TELESCOPE,
            referent=SCOPE,
            initiator=OBSERVATORY.name,
            source=LOGBOOK,
        ),
    ),
)

# The astronomer mounts a camera on any telescope, one with a camera
# already included, so nothing but having started the pair keeps it from
# running twice in a session.
ATTACH_ANY = Intent(
    "attach_any",
    roles={SCOPE: Existing(TELESCOPE)},
    steps=(
        EventStep(
            ATTACH_CAMERA,
            creates=CAMERA_ROLE,
            links={MOUNTED_ON: SCOPE},
            initiator=ASTRONOMER.name,
        ),
    ),
)

# The astronomer refocuses a telescope with the camera mounted on it.
REFOCUS_MOUNTED = Intent(
    "refocus_mounted",
    roles={
        SCOPE: Existing(TELESCOPE),
        CAMERA_ROLE: Existing(CAMERA, where=of(SCOPE)),
    },
    steps=(REFOCUS_STEP,),
)

# A refocus beside any entity at all, so it has a binding per telescope
# and entity: twelve, with three telescopes and a camera.
REFOCUS_BESIDE = Intent(
    "refocus_beside",
    roles={SCOPE: Existing(TELESCOPE), OTHER: Existing(ANY)},
    steps=(REFOCUS_STEP,),
)

# A band only installing a telescope fills, so each install is a session.
INSTALL_BAND = BenchmarkConfig(
    pack="synthetic",
    tiers=Tiers(edges=(6, 7), mix=(1,)),
    grid=Grid(num_sessions=(1,)),
)


def _generate(
    script: Iterable[Wish], pack: LoadedPack, num_sessions: int
) -> Generated:
    """Generate with every session in the install band, picking as scripted."""

    return generate_scripted(
        script, pack, INSTALL_BAND, ScenarioKey(1, num_sessions)
    )


def _bindings(offer: Offer, intent: Intent) -> list[Binding]:
    """The intent's bindings on the offered list, in their order there."""

    return [
        candidate.binding
        for candidate in offer.legal
        if candidate.intent == intent.name
    ]


def _first_offer(generated: Generated, session: int) -> Offer:
    """What the chooser was first shown in the session."""

    return next(offer for offer in generated.offers if offer.session == session)


def _created(base_log: Log, action_type: str) -> list[InitEvent]:
    """The INIT events of the ActionType, in log order."""

    return [
        record
        for record in base_log.records
        if isinstance(record, InitEvent) and record.action_type == action_type
    ]


def _telescopes(base_log: Log) -> set[Binding]:
    """A binding of each telescope installed."""

    return {(event.new_id,) for event in _created(base_log, INSTALL_TELESCOPE)}


def _telescope(name: str, condition: WorldValue) -> Entry:
    """A telescope holding the condition and nothing else."""

    return Entry(TELESCOPE, NodeId(name), {CONDITION: Stamped(condition, 1)})


def test_an_intent_is_offered_once_per_entity_its_filter_passes() -> None:
    generated = _generate(
        [INSTALL.name, INSTALL.name, First(RETIRE_LIVE.name)],
        load(with_intents(RETIRE_LIVE)),
        num_sessions=4,
    )

    telescopes = _telescopes(generated.base_log)
    retired = generated.chooser_log.picks[2].chosen.binding
    session_3 = _first_offer(generated, session=3)
    session_4 = _first_offer(generated, session=4)

    assert sorted(_bindings(session_3, RETIRE_LIVE)) == sorted(telescopes)
    # The next session finds the retired telescope terminal, so its filter
    # leaves it out before a dry run could be refused.
    assert _bindings(session_4, RETIRE_LIVE) == [*telescopes - {retired}]
    assert RETIRE_LIVE.name not in {
        intent for intent, _ in generated.report.refusals
    }


def test_a_role_with_of_binds_only_entities_linked_to_an_earlier_one() -> None:
    # A camera on each telescope, as the attach's filter takes a bare one.
    generated = _generate(
        [INSTALL.name, INSTALL.name, First(ATTACH.name), First(ATTACH.name)],
        load(with_intents(REFOCUS_MOUNTED)),
        num_sessions=4,
    )

    cameras = _created(generated.base_log, ATTACH_CAMERA)
    session_4 = _first_offer(generated, session=4)

    # Each telescope with its own camera, never the other's.
    assert len(cameras) == 2
    assert sorted(_bindings(session_4, REFOCUS_MOUNTED)) == sorted(
        (camera.links[MOUNTED_ON], camera.new_id) for camera in cameras
    )


def test_a_started_binding_is_not_offered_again_but_another_is() -> None:
    generated = _generate(
        [INSTALL.name, INSTALL.name, First(ATTACH_ANY.name)],
        load(with_intents(ATTACH_ANY)),
        num_sessions=4,
    )

    telescopes = _telescopes(generated.base_log)
    attached = generated.chooser_log.picks[2].chosen.binding
    # The third pick is the attach, so the fourth offer follows it.
    after_pick = generated.offers[3]
    next_session = _first_offer(generated, session=4)

    assert after_pick.session == 3
    assert _bindings(after_pick, ATTACH_ANY) == [*telescopes - {attached}]
    assert set(_bindings(next_session, ATTACH_ANY)) == telescopes


def test_a_filter_whose_verdict_is_undecided_binds_nothing() -> None:
    pack = load(with_intents(RETIRE_LIVE))
    in_use = _telescope("in_use", OBSERVING)
    # Retired by one source and still in use by another: no truth to read.
    contested = _telescope("contested", Contested(OBSERVING, RETIRED))
    registry = Registry(freeze({e.id: e for e in (in_use, contested)}))

    assert bindings(pack.intents[RETIRE_LIVE.name], registry, pack) == (
        (in_use.id,),
    )


# Sessions long enough for telescopes and cameras to pile up.
UNIFORM_CONFIG = BenchmarkConfig(
    pack="synthetic",
    tiers=Tiers(edges=(4, 8, 12, 16), mix=(1, 2, 1)),
    grid=Grid(num_sessions=(8,)),
)


def test_uniform_picks_an_intent_alike_however_many_bindings_it_has() -> None:
    pack = load(with_intents(REFOCUS_MOUNTED, REFOCUS_BESIDE))
    picked: Counter[str] = Counter()

    for seed in range(40):
        # Uniform's picks, with what it was offered at each.
        chooser = Recording(Uniform())
        _, chooser_log, _ = generate(
            ScenarioKey(seed, 8), pack, UNIFORM_CONFIG, chooser
        )

        for offer, pick in zip(chooser.offers, chooser_log.picks, strict=True):
            many = len(_bindings(offer, REFOCUS_BESIDE))
            one = len(_bindings(offer, REFOCUS_MOUNTED))
            if many >= 10 and one == 1:
                picked[pick.chosen.intent] += 1

    # A pick over candidates would favour ten bindings or more over one at
    # least ten to one, so a factor of two either way is a wide margin.
    beside, mounted = picked[REFOCUS_BESIDE.name], picked[REFOCUS_MOUNTED.name]
    assert mounted > 20
    assert mounted / 2 < beside < mounted * 2
