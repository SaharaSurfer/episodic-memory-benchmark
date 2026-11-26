from collections.abc import Mapping
from dataclasses import replace
from decimal import Decimal

import pytest
from hypothesis import given, settings

from mbench.core.legality.predicate import Refusal
from mbench.core.log_builder import LogBuilder
from mbench.core.records.commands import InitCommand, MutateCommand, ReadCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import AcceptedCommand, IntentStep, SessionRow
from mbench.core.records.seeds import fork_seed
from mbench.core.values.day_offset import DayOffset
from mbench.core.values.samplers import Choice
from mbench.packs.declared import (
    FORCE,
    Alt,
    DisclosureStep,
    Each,
    Existing,
    InitStep,
    Intent,
    MutateStep,
    Pack,
    Step,
    Unchecked,
    from_value,
    live,
    of,
    unchecked,
)
from mbench.packs.loader import load
from mbench.packs.spec import LoadedPack
from mbench.scenario.choosers import Binding
from mbench.scenario.commitments import Commitment, Commitments
from mbench.scenario.dry_runs import (
    DryRuns,
    GroupRefusal,
    GroupRun,
    StepRefusal,
)
from mbench.scenario.intents import bindings
from mbench.scenario.key import ScenarioKey
from tests.packs.base.behaviour import (
    ATTACH,
    CAMERA_ROLE,
    DECISION_STEP,
    INSTALL,
    INSTALL_AND_ATTACH,
    INSTALL_STEP,
    LOGBOOK,
    REPAIR_OR_RETIRE,
    REPAIR_STEP,
    RETIRE,
    RETIRE_LIVE,
    RETURN_AND_ATTACH,
    RETURN_FROM_REPAIR,
    SCOPE,
    ungated_cameras,
    with_intents,
)
from tests.packs.base.pack import (
    ASTRONOMER,
    ATTACH_CAMERA,
    BASE_PACK,
    CAMERA,
    INSTALL_TELESCOPE,
    MOUNTED_ON,
    OBSERVATORY,
    REFOCUS_TELESCOPE,
    RETIRE_TELESCOPE,
    TELESCOPE,
)
from tests.packs.base.samplers import (
    INSTALLED_ON,
    drawing_the_install_day,
)
from tests.scenario.fixtures import (
    CAMERAS_THREE_DAYS_BACK,
    INSTALL_THEN_DECIDE,
    INSTALL_TWO,
    REFOCUS_EACH,
    REFOCUS_IN_TWO,
    REFOCUS_LATE,
    REFOCUS_SOON,
    REPAIR_AND_RETURN_IN_TWO,
    RETURN_OR_RETIRE_AFTER_FOUR_DAYS,
    SCOPES,
    SERVICE_ALL,
    cameras_attached,
    install_then_refocus,
)
from tests.scenario.scripted import SEEDS


class _Scenario:
    """A log built by committing dry runs, as generation's loop does."""

    def __init__(
        self,
        pack: LoadedPack,
        num_sessions: int = 4,
        caps: Mapping[str, int] | None = None,
        seed: int = 1,
    ) -> None:
        """An empty log of `num_sessions` sessions, the caps as given."""

        self.pack = pack
        self.builder = LogBuilder(
            pack,
            id_seed=fork_seed(seed, "ids"),
            sessions={
                index: SessionRow(index, 1)
                for index in range(1, num_sessions + 1)
            },
        )
        self.commitments = Commitments(num_sessions)
        self.dry_runs = DryRuns(
            ScenarioKey(seed, num_sessions),
            pack,
            self.builder,
            caps or {},
            self.commitments,
            num_sessions,
        )

    def binding(self, intent: str, index: int = 0) -> Binding:
        """The intent's binding at this place, the bindings sorted by id."""

        return bindings(
            self.pack.intents[intent], self.builder.registry, self.pack
        )[index]

    def start(
        self, intent: str, session: int, binding: Binding | None = None
    ) -> GroupRun | GroupRefusal:
        """The start's dry run, its first binding unless one is given."""

        if binding is None:
            binding = self.binding(intent)

        return self.dry_runs.start(self.pack.intents[intent], binding, session)

    def run_start(
        self, intent: str, session: int, binding: Binding | None = None
    ) -> GroupRun:
        """Start the intent and commit its run, as a pick of it would."""

        if binding is None:
            binding = self.binding(intent)
        run = self.start(intent, session, binding)
        assert isinstance(run, GroupRun), run

        self.builder.commit(run.run)
        self.commitments.start(self.pack.intents[intent], binding, run, session)
        return run

    def commitment(self, intent: str, session: int) -> Commitment:
        """The intent's one step group due in the session."""

        (commitment,) = [
            c for c in self.commitments.due(session) if c.intent.name == intent
        ]

        return commitment

    def due(self, intent: str, session: int) -> GroupRun | GroupRefusal:
        """The dry run of the intent's one step group due in the session."""

        return self.dry_runs.due(self.commitment(intent, session), session)

    def run_due(self, intent: str, session: int) -> GroupRun:
        """Run the intent's due step group and commit it."""

        commitment = self.commitment(intent, session)
        run = self.dry_runs.due(commitment, session)
        assert isinstance(run, GroupRun), run

        self.builder.commit(run.run)
        self.commitments.advance(commitment.instance, run, session)
        return run


def _installed(
    scenario: _Scenario, count: int, session: int = 1
) -> list[NodeId]:
    """Install this many telescopes in the session; their ids by id."""

    return sorted(
        scenario.run_start(INSTALL.name, session).entities[SCOPE]
        for _ in range(count)
    )


def _of_type(run: GroupRun, action_type: str) -> list[AcceptedCommand]:
    """The run's accepted commands of the ActionType, in order."""

    return [
        accepted
        for accepted in run.run.accepted
        if isinstance(accepted.command, InitCommand | MutateCommand)
        and accepted.command.action_type == action_type
    ]


# `one_of`

PACK = load(with_intents(RETIRE_LIVE))

SPARE = "spare"
# The astronomer installs a spare telescope, which uses no role of the arc.
INSTALL_SPARE = InitStep(
    INSTALL_TELESCOPE, creates=SPARE, initiator=ASTRONOMER.name
)
# The logbook reads out the camera the decision may have mounted.
READ_CAMERA = DisclosureStep(
    CAMERA_ROLE, initiator=OBSERVATORY.name, source=LOGBOOK
)


def _decide_then(name: str, *later: Step) -> Intent:
    """The decision arc, these steps after its decision."""

    return replace(
        REPAIR_OR_RETIRE, name=name, steps=(REPAIR_STEP, DECISION_STEP, *later)
    )


# The camera read-out and the spare run with the decision.
READ_CAMERA_AT_ONCE = _decide_then(
    "read_camera_at_once", READ_CAMERA, INSTALL_SPARE
)
SPARE_AT_ONCE = _decide_then("spare_at_once", INSTALL_SPARE)


def _keeping(intent: Intent, *kept: Alt) -> Intent:
    """The intent with its decision holding only these, in this order."""

    repair, _, *later = intent.steps
    decision = replace(DECISION_STEP, alternatives=kept)

    return replace(intent, steps=(repair, decision, *later))


def _repaired(
    pack: LoadedPack,
    intent: str = REPAIR_OR_RETIRE.name,
    seed: int = 1,
    caps: Mapping[str, int] | None = None,
) -> _Scenario:
    """Session 1 installs a telescope, session 2 sends it off by the arc."""

    scenario = _Scenario(pack, num_sessions=5, caps=caps, seed=seed)
    _installed(scenario, 1)
    scenario.run_start(intent, session=2)

    return scenario


def _decided(pack: LoadedPack, seed: int) -> GroupRun:
    """The decision's dry run in session 3, after a repair in session 2."""

    run = _repaired(pack, seed=seed).due(REPAIR_OR_RETIRE.name, session=3)
    assert isinstance(run, GroupRun)

    return run


def _gated_out(
    pack: LoadedPack, intent: str, seed: int = 1
) -> tuple[_Scenario, GroupRun | GroupRefusal]:
    """The decision's dry run in session 4, the telescope brought back."""

    # A session apart: once a session writes the telescope's condition, a
    # second write is refused.
    scenario = _repaired(pack, intent, seed)
    scenario.run_start(RETURN_FROM_REPAIR.name, session=3)

    return scenario, scenario.due(intent, session=4)


def _mounts(run: GroupRun) -> bool:
    """Whether the run mounts a camera: the return was drawn, not retiral."""

    return bool(_of_type(run, ATTACH_CAMERA))


def test_alternatives_that_both_pass_are_drawn_by_their_weights() -> None:
    runs = [_decided(PACK, seed) for seed in range(200)]

    # Weighted 4 : 1, so about 160 of 200 draws mount a camera; wide enough
    # to hold the draw's spread, narrow enough to fail 1 : 1 or 1 : 4.
    assert 130 <= sum(map(_mounts, runs)) <= 185
    # Neither alternative was blocked in any of them.
    assert all(run.blocked == () for run in runs)


GATED_PACK = load(with_intents(READ_CAMERA_AT_ONCE, SPARE_AT_ONCE))


@given(seed=SEEDS)
@settings(max_examples=25)
def test_with_the_first_alternative_gated_out_the_second_is_drawn(
    seed: int,
) -> None:
    _, run = _gated_out(GATED_PACK, REPAIR_OR_RETIRE.name, seed)

    assert isinstance(run, GroupRun)
    assert not _mounts(run)
    assert _of_type(run, RETIRE_TELESCOPE)
    assert run.blocked == (1,)


@given(seed=SEEDS)
@settings(max_examples=25)
def test_with_the_first_alternative_at_the_live_cap_the_second_is_drawn(
    seed: int,
) -> None:
    # One camera at most, mounted on another telescope in session 1.
    scenario = _Scenario(PACK, caps={CAMERA: 1}, seed=seed)
    mounted = scenario.run_start(INSTALL.name, session=1).entities[SCOPE]
    scenario.run_start(ATTACH.name, session=1, binding=(mounted,))
    repaired = scenario.run_start(INSTALL.name, session=1).entities[SCOPE]
    scenario.run_start(REPAIR_OR_RETIRE.name, session=2, binding=(repaired,))

    run = scenario.due(REPAIR_OR_RETIRE.name, session=3)

    assert isinstance(run, GroupRun)
    assert not _mounts(run)
    assert run.blocked == (1,)


# The spare is a second telescope, so it counts against their cap.
SPARE_ALT = Alt((INSTALL_SPARE,))
RETURN_THEN_SPARE = _keeping(
    replace(REPAIR_OR_RETIRE, name="return_then_spare"),
    RETURN_AND_ATTACH,
    SPARE_ALT,
)
SPARE_THEN_RETURN = _keeping(
    replace(REPAIR_OR_RETIRE, name="spare_then_return"),
    SPARE_ALT,
    RETURN_AND_ATTACH,
)
REFUSALS_PACK = load(
    with_intents(RETIRE_LIVE, RETURN_THEN_SPARE, SPARE_THEN_RETURN)
)


@pytest.mark.parametrize(
    ("intent", "refusal"),
    [
        pytest.param(RETURN_THEN_SPARE, Refusal.GATE_FAILED, id="return"),
        pytest.param(SPARE_THEN_RETURN, StepRefusal.LIVE_CAP, id="spare"),
    ],
)
def test_with_every_alternative_refused_the_first_ones_refusal_is_returned(
    intent: Intent, refusal: GroupRefusal
) -> None:
    # Session 3 retires the telescope while it is away for repair, so it
    # can't come back, and installs another, so no spare fits the cap.
    scenario = _Scenario(REFUSALS_PACK, num_sessions=5, caps={TELESCOPE: 1})
    _installed(scenario, 1)
    scenario.run_start(intent.name, session=2)
    scenario.run_start(RETIRE_LIVE.name, session=3)
    _installed(scenario, 1, session=3)

    assert scenario.due(intent.name, session=4) is refusal


def test_a_run_names_only_the_roles_its_drawn_alternative_made() -> None:
    runs = [_decided(PACK, seed) for seed in range(10)]

    # The return mounts a camera in the arc's camera role; the retiral
    # makes nothing, so the steps waiting on that role are skipped later.
    assert {_mounts(run) for run in runs} == {True, False}
    assert all((CAMERA_ROLE in run.entities) == _mounts(run) for run in runs)


def test_a_step_in_the_decisions_group_on_an_unmade_role_is_skipped() -> None:
    _, run = _gated_out(GATED_PACK, READ_CAMERA_AT_ONCE.name)

    assert isinstance(run, GroupRun)
    assert run.skipped == (2,)
    assert [accepted.intent_step for accepted in run.run.accepted] == [
        IntentStep(READ_CAMERA_AT_ONCE.name, step=1, instance=2),
        IntentStep(READ_CAMERA_AT_ONCE.name, step=3, instance=2),
    ]


@given(seed=SEEDS)
@settings(max_examples=25)
def test_steps_after_the_draw_fill_alike_whichever_alternative_it_was(
    seed: int,
) -> None:
    _, run = _gated_out(GATED_PACK, SPARE_AT_ONCE.name, seed)
    # Here the retiral is the decision's first alternative, not its second.
    alone_pack = load(with_intents(_keeping(SPARE_AT_ONCE, RETIRE)))
    _, alone = _gated_out(alone_pack, SPARE_AT_ONCE.name, seed)

    # The spare after the decision fills from the group's stream, not the
    # drawn alternative's, so its values are the same in both.
    assert isinstance(run, GroupRun)
    assert isinstance(alone, GroupRun)
    assert run.run.accepted == alone.run.accepted


@given(seed=SEEDS)
@settings(max_examples=25)
def test_the_undrawn_alternatives_dry_run_leaves_no_trace(seed: int) -> None:
    def decide_then_install(pack: LoadedPack) -> tuple[bool, GroupRun]:
        """Whether the committed decision mounted; an install's run after."""

        scenario = _repaired(pack, seed=seed)
        decision = scenario.run_due(REPAIR_OR_RETIRE.name, session=3)
        install = scenario.start(INSTALL.name, session=3)
        assert isinstance(install, GroupRun)

        return _mounts(decision), install

    mounted, install = decide_then_install(PACK)
    kept = RETURN_AND_ATTACH if mounted else RETIRE
    alone_pack = load(
        with_intents(RETIRE_LIVE, _keeping(REPAIR_OR_RETIRE, kept))
    )

    # Ids are drawn from one stream across the log, so an id the undrawn
    # alternative drew would shift the new telescope's. The decision's own
    # records aren't compared: kept alone, an alternative may sit at another
    # index, and so fill from another stream.
    _, alone = decide_then_install(alone_pack)
    assert install.run.accepted == alone.run.accepted


# `Each` roles

CAMERAS = "cameras"

# The astronomer refocuses every telescope, retired or not.
REFOCUS_EVERY = Intent(
    "refocus_every", roles={SCOPES: Each(TELESCOPE)}, steps=(REFOCUS_EACH,)
)

# Only the cameras on the telescope bound.
INSPECT_MOUNTED = Intent(
    "inspect_mounted",
    roles={SCOPE: Existing(TELESCOPE), CAMERAS: Each(CAMERA, where=of(SCOPE))},
    steps=(
        DisclosureStep(CAMERAS, initiator=OBSERVATORY.name, source=LOGBOOK),
    ),
)

EACH_PACK = load(
    with_intents(SERVICE_ALL, REFOCUS_EVERY, INSPECT_MOUNTED, RETIRE_LIVE)
)

# A camera mounted on every telescope, the link opting out of the filter.
MOUNT_ON_EVERY = Intent(
    "mount_on_every",
    roles={SCOPES: Each(TELESCOPE)},
    steps=(
        InitStep(
            ATTACH_CAMERA,
            creates=CAMERA_ROLE,
            links={MOUNTED_ON: unchecked(SCOPES)},
            initiator=ASTRONOMER.name,
        ),
    ),
)


def test_a_step_over_an_each_role_runs_once_per_match_in_id_order() -> None:
    scenario = _Scenario(EACH_PACK)
    first = scenario.run_start(INSTALL.name, 1).entities[SCOPE]
    second = scenario.run_start(INSTALL.name, 1).entities[SCOPE]

    run = scenario.start(SERVICE_ALL.name, session=2)

    assert isinstance(run, GroupRun)
    # Installed out of id order, so the order below is the ids', not the log's.
    assert first > second
    refocus_1, refocus_2, install = run.run.accepted
    assert [
        (command.session, command.action_type, command.referent)
        for command in (refocus_1.command, refocus_2.command)
        if isinstance(command, MutateCommand)
    ] == [(2, REFOCUS_TELESCOPE, scope) for scope in (second, first)]
    # One step group: the expanded step keeps its one step number.
    assert [refocus_1.intent_step, refocus_2.intent_step] == [
        IntentStep(SERVICE_ALL.name, step=0, instance=3)
    ] * 2
    assert install.intent_step == IntentStep(
        SERVICE_ALL.name, step=1, instance=3
    )


def test_a_step_over_an_each_role_binding_nothing_runs_none() -> None:
    run = _Scenario(EACH_PACK).start(SERVICE_ALL.name, session=1)

    assert isinstance(run, GroupRun)
    (install,) = run.run.accepted
    assert install.intent_step == IntentStep(
        SERVICE_ALL.name, step=1, instance=1
    )
    assert run.skipped == ()


def test_a_refused_expanded_step_refuses_the_whole_candidate() -> None:
    scenario = _Scenario(EACH_PACK)
    _, last = _installed(scenario, 2)
    passed_before = scenario.start(REFOCUS_EVERY.name, session=2)

    # The later telescope by id retired: the refocus of the first passes,
    # then the last's is refused.
    scenario.run_start(RETIRE_LIVE.name, session=2, binding=(last,))

    assert isinstance(passed_before, GroupRun)
    assert scenario.start(REFOCUS_EVERY.name, session=2) is Refusal.NOT_LIVE
    assert scenario.dry_runs.refusals == {
        (REFOCUS_EVERY.name, Refusal.NOT_LIVE): 1
    }


def test_an_init_linking_to_an_each_role_is_not_implemented() -> None:
    scenario = _Scenario(load(ungated_cameras(with_intents(MOUNT_ON_EVERY))))
    _installed(scenario, 1)

    with pytest.raises(NotImplementedError, match=MOUNT_ON_EVERY.name):
        scenario.start(MOUNT_ON_EVERY.name, session=2)


def test_an_each_role_with_of_reads_only_the_bound_roles_entities() -> None:
    scenario = _Scenario(EACH_PACK)
    scopes = _installed(scenario, 2)
    cameras = {
        scope: scenario.run_start(ATTACH.name, 2, binding=(scope,)).entities[
            CAMERA_ROLE
        ]
        for scope in scopes
    }

    for scope in scopes:
        run = scenario.start(INSPECT_MOUNTED.name, 3, binding=(scope,))

        assert isinstance(run, GroupRun)
        (read,) = run.run.accepted
        assert read.command == ReadCommand(
            session=3,
            initiator=OBSERVATORY.name,
            source=LOGBOOK,
            entity=cameras[scope],
        )


# Live caps

CAPS_PACK = load(with_intents(RETIRE_LIVE, INSTALL_TWO))


def test_at_the_cap_an_init_is_refused_until_one_turns_terminal() -> None:
    scenario = _Scenario(CAPS_PACK, caps={TELESCOPE: 1})
    _installed(scenario, 1)

    at_cap = scenario.start(INSTALL.name, session=1)
    scenario.run_start(RETIRE_LIVE.name, session=2)

    assert at_cap is StepRefusal.LIVE_CAP
    assert scenario.dry_runs.refusals == {
        (INSTALL.name, StepRefusal.LIVE_CAP): 1
    }
    assert isinstance(scenario.start(INSTALL.name, session=2), GroupRun)


def test_a_groups_earlier_inits_count_against_the_cap() -> None:
    scenario = _Scenario(CAPS_PACK, caps={TELESCOPE: 2})
    at_start = scenario.start(INSTALL_TWO.name, session=1)
    _installed(scenario, 1)

    assert isinstance(at_start, GroupRun)
    # The first of its INITs would still fit, so only the second is refused.
    assert isinstance(scenario.start(INSTALL.name, session=1), GroupRun)
    assert scenario.start(INSTALL_TWO.name, session=1) is StepRefusal.LIVE_CAP


# Endpoint filters


def _attach(scope: str | Unchecked) -> InitStep:
    """The astronomer mounts a camera on the telescope the link names."""

    return InitStep(
        ATTACH_CAMERA,
        creates=CAMERA_ROLE,
        links={MOUNTED_ON: scope},
        initiator=ASTRONOMER.name,
    )


# A camera on a live telescope, its link opting out of the role's filter.
ATTACH_UNCHECKED = Intent(
    "attach_unchecked",
    roles={SCOPE: Existing(TELESCOPE, where=live)},
    steps=(_attach(unchecked(SCOPE)),),
)


def _retire_and_mount(name: str, link: str | Unchecked) -> Intent:
    """Retire a live telescope, and mount a camera on it in the same group."""

    # An intent that moves its own endpoint before linking to it: the
    # filter it bound by no longer passes at the INIT.
    return Intent(
        name,
        roles={SCOPE: Existing(TELESCOPE, where=live)},
        steps=(
            MutateStep(
                RETIRE_TELESCOPE,
                referent=SCOPE,
                initiator=OBSERVATORY.name,
                source=LOGBOOK,
            ),
            _attach(link),
        ),
    )


# It changes its own endpoint first, so it opts out.
RETIRE_AND_MOUNT = _retire_and_mount("retire_and_mount", unchecked(SCOPE))
# The same still naming the filter, which its INIT can never pass.
RETIRE_AND_MOUNT_CHECKED = _retire_and_mount("retire_and_mount_checked", SCOPE)

FILTERS_PACK = load(
    ungated_cameras(
        with_intents(
            ATTACH_UNCHECKED,
            RETIRE_AND_MOUNT,
            RETIRE_AND_MOUNT_CHECKED,
            RETIRE_LIVE,
        )
    )
)


def _camera_init(run: GroupRun) -> InitCommand:
    """The run's one command mounting a camera."""

    (accepted,) = _of_type(run, ATTACH_CAMERA)
    assert isinstance(accepted.command, InitCommand)

    return accepted.command


@pytest.mark.parametrize(
    ("intent", "filters"),
    [
        (ATTACH.name, {MOUNTED_ON: f"{ATTACH.name}.{SCOPE}"}),
        (ATTACH_UNCHECKED.name, {}),
    ],
)
def test_a_start_steps_init_names_the_filters_of_its_links_roles(
    intent: str, filters: dict[str, str]
) -> None:
    scenario = _Scenario(FILTERS_PACK)
    _installed(scenario, 1)

    run = scenario.start(intent, session=1)

    assert isinstance(run, GroupRun)
    assert _camera_init(run).filters == filters


def test_a_due_init_whose_endpoint_closed_meanwhile_is_refused_for_it() -> None:
    scenario = _Scenario(FILTERS_PACK)

    # The arc's telescope is installed in session 1. In session 2, the
    # first of the camera's window, another intent retires it first.
    scenario.run_start(INSTALL_AND_ATTACH.name, session=1)
    scenario.run_start(RETIRE_LIVE.name, session=2)

    assert (
        scenario.due(INSTALL_AND_ATTACH.name, 2)
        is Refusal.ENDPOINT_FILTER_FAILED
    )


def test_a_due_init_whose_endpoint_is_still_live_creates_its_entity() -> None:
    scenario = _Scenario(FILTERS_PACK)
    scenario.run_start(INSTALL_AND_ATTACH.name, session=1)

    run = scenario.due(INSTALL_AND_ATTACH.name, 2)

    assert isinstance(run, GroupRun)
    assert CAMERA_ROLE in run.entities
    assert _camera_init(run).filters == {
        MOUNTED_ON: f"{INSTALL_AND_ATTACH.name}.{SCOPE}"
    }


def test_an_intent_changing_its_own_endpoint_runs_once_it_opts_out() -> None:
    # Installed in session 1, as retiring it then would write its condition
    # twice in one session.
    scenario = _Scenario(FILTERS_PACK)
    (telescope,) = _installed(scenario, 1)

    run = scenario.start(RETIRE_AND_MOUNT.name, session=2)

    assert isinstance(run, GroupRun)
    assert _camera_init(run).links == {MOUNTED_ON: telescope}
    assert _camera_init(run).filters == {}
    # Naming the filter, the same intent is refused.
    assert (
        scenario.start(RETIRE_AND_MOUNT_CHECKED.name, session=2)
        is Refusal.ENDPOINT_FILTER_FAILED
    )


# The date test


# Its refocus is forced the next session, at least five days after the
# install day, drawn as the day the telescope was installed.
REFOCUS_AFTER_INSTALL_DAY = install_then_refocus(
    "refocus_after_install_day", (1, 1), FORCE, (from_value(INSTALLED_ON), None)
)
# Its READ of the new telescope is forced the next session, on or after the
# install day: a READ's ETA reads the entity it states.
READ_AFTER_INSTALL_DAY = Intent(
    "read_after_install_day",
    roles={},
    steps=(
        INSTALL_STEP,
        DisclosureStep(
            SCOPE,
            initiator=OBSERVATORY.name,
            source=LOGBOOK,
            after=(1, 1),
            then=FORCE,
            eta=(from_value(INSTALLED_ON), None),
        ),
    ),
)


def _dates_pack(*intents: Intent, base: Pack = BASE_PACK) -> LoadedPack:
    """The synthetic behaviour on `base` with these intents."""

    return load(with_intents(*intents, base=base))


# A telescope dated five days on, so a refocus from that day is too.
INSTALLED_IN_FIVE_DAYS = drawing_the_install_day(
    Choice((DayOffset(Decimal(5)),))
)
# A camera dated a day back can go on a telescope installed in its
# session.
CAMERAS_A_DAY_BACK = cameras_attached(1)


@pytest.mark.parametrize(
    ("late", "pack"),
    [
        pytest.param(
            REFOCUS_LATE, _dates_pack(REFOCUS_LATE, REFOCUS_SOON), id="eta"
        ),
        pytest.param(
            REFOCUS_AFTER_INSTALL_DAY,
            _dates_pack(
                REFOCUS_AFTER_INSTALL_DAY,
                REFOCUS_SOON,
                base=INSTALLED_IN_FIVE_DAYS,
            ),
            id="from-value",
        ),
        pytest.param(
            READ_AFTER_INSTALL_DAY,
            _dates_pack(
                READ_AFTER_INSTALL_DAY,
                REFOCUS_SOON,
                base=INSTALLED_IN_FIVE_DAYS,
            ),
            id="read-from-value",
        ),
    ],
)
def test_a_start_squeezing_a_reserved_gap_is_refused_and_counted(
    late: Intent, pack: LoadedPack
) -> None:
    scenario = _Scenario(pack, num_sessions=2)
    before = scenario.start(REFOCUS_SOON.name, session=1)

    # The late step, reserved for session 2.
    scenario.run_start(late.name, session=1)

    assert isinstance(before, GroupRun)
    assert (
        scenario.start(REFOCUS_SOON.name, session=1)
        is StepRefusal.DATE_INFEASIBLE
    )
    assert scenario.dry_runs.refusals == {
        (REFOCUS_SOON.name, StepRefusal.DATE_INFEASIBLE): 1
    }


def test_a_start_dated_before_its_linked_entitys_session_is_refused() -> None:
    # A camera mounted on a telescope in its install session would date
    # three days before it. A session later it fits.
    scenario = _Scenario(_dates_pack(base=CAMERAS_THREE_DAYS_BACK), 2)
    _installed(scenario, 1)

    assert scenario.start(ATTACH.name, session=1) is StepRefusal.DATE_INFEASIBLE
    assert isinstance(scenario.start(ATTACH.name, session=2), GroupRun)


def test_a_one_of_refused_by_legality_and_by_dates_is_refused_for_dates() -> (
    None
):
    # The return comes first, so a refusal for dates must win over a
    # refusal for legality before it.
    intent = RETURN_OR_RETIRE_AFTER_FOUR_DAYS
    scenario = _Scenario(_dates_pack(REFOCUS_IN_TWO, intent), num_sessions=4)

    # Both start in session 1. The forced refocus reserved for session 3
    # holds sessions 2 and 3 within three days of session 1, so the step
    # four days on fits only in session 4.
    scenario.run_start(REFOCUS_IN_TWO.name, session=1)
    scenario.run_start(intent.name, session=1)

    # Its return is refused by legality, its retiral by dates.
    assert scenario.due(intent.name, 2) is StepRefusal.DATE_INFEASIBLE
    scenario.run_due(REFOCUS_IN_TWO.name, 3)
    assert scenario.due(intent.name, 3) is StepRefusal.DATE_INFEASIBLE
    assert isinstance(scenario.due(intent.name, 4), GroupRun)


@pytest.mark.parametrize(
    ("base", "blocked"),
    [
        pytest.param(CAMERAS_THREE_DAYS_BACK, (1,), id="camera-too-early"),
        pytest.param(CAMERAS_A_DAY_BACK, (), id="camera-fits"),
    ],
)
@given(seed=SEEDS)
@settings(max_examples=20)
def test_a_one_of_alternative_failing_only_the_date_test_is_never_drawn(
    base: Pack, blocked: tuple[int, ...], seed: int
) -> None:
    # Session 2 decides, at most two days on. The retiral has no date to
    # fail.
    scenario = _Scenario(
        _dates_pack(INSTALL_THEN_DECIDE, base=base), num_sessions=2, seed=seed
    )
    scenario.run_start(INSTALL_THEN_DECIDE.name, session=1)

    run = scenario.due(INSTALL_THEN_DECIDE.name, 2)

    assert isinstance(run, GroupRun)
    assert run.blocked == blocked
    if blocked:
        assert not _mounts(run)


# Tallies

TALLY_PACK = load(with_intents(REPAIR_AND_RETURN_IN_TWO))


def test_a_refused_dry_run_is_tried_but_not_passed() -> None:
    scenario = _Scenario(TALLY_PACK)
    # Three telescopes take every mount code, so the fourth is refused.
    _installed(scenario, 3)

    refused = scenario.start(INSTALL.name, session=1)

    assert not isinstance(refused, GroupRun)
    assert scenario.dry_runs.tried == {(INSTALL.name, 0): 4}
    assert scenario.dry_runs.passed == {(INSTALL.name, 0): 3}


def test_a_due_step_group_is_tallied_under_its_windowed_step() -> None:
    scenario = _Scenario(TALLY_PACK)
    _installed(scenario, 1)
    scenario.run_start(REPAIR_AND_RETURN_IN_TWO.name, session=2)

    scenario.run_due(REPAIR_AND_RETURN_IN_TWO.name, session=4)

    key = (REPAIR_AND_RETURN_IN_TWO.name, 1)
    assert scenario.dry_runs.tried[key] == 1
    assert scenario.dry_runs.passed[key] == 1


def test_a_refused_due_group_is_tried_but_not_counted_a_refusal() -> None:
    # The telescope is retired while away for repair, so it can neither
    # come back nor be retired again.
    scenario = _repaired(PACK)
    scenario.run_start(RETIRE_LIVE.name, session=3)

    assert scenario.due(REPAIR_OR_RETIRE.name, session=4) is Refusal.GATE_FAILED
    assert scenario.dry_runs.tried[(REPAIR_OR_RETIRE.name, 1)] == 1
    assert (REPAIR_OR_RETIRE.name, 1) not in scenario.dry_runs.passed
    assert scenario.dry_runs.refusals == {}
