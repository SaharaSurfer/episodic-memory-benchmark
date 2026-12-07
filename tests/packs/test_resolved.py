from dataclasses import replace

from mbench.packs.declared import (
    ANY,
    FORCE,
    Existing,
    InitStep,
    Intent,
    MutateStep,
    Pack,
)
from mbench.packs.personas import read_personas
from mbench.packs.resolved import ResolvedPack, role_types
from mbench.packs.spec import Framing
from tests.packs.base.behaviour import (
    ASK_ABOUT,
    CAMERA_ROLE,
    INSTALL_AND_ATTACH,
    REPAIR_AND_RETURN,
    REPAIR_STEP,
    RETURN_STEP,
    SCOPE,
    SUBJECT,
    SYNTHETIC_PACK,
    with_intents,
)
from tests.packs.base.pack import (
    ASTRONOMER,
    ATTACH_CAMERA,
    BASE_PACK,
    CAMERA,
    REPAIR_TELESCOPE,
    STARGAZER,
    TELESCOPE,
)
from tests.packs.base.values import OBSERVING, REPAIRING, RETIRED


def _resolved(pack: Pack) -> ResolvedPack:
    """The pack resolved with the personas its files hold."""

    return ResolvedPack.of(
        pack,
        {
            speaker.id: read_personas(pack.folder / speaker.personas)
            for speaker in pack.dialogue.speakers
        },
    )


def test_a_types_action_types_are_those_its_block_declares() -> None:
    resolved = _resolved(BASE_PACK)

    assert {action.name for action in resolved.actions[CAMERA]} == {
        ATTACH_CAMERA
    }


def test_a_types_statuses_are_every_one_its_actions_reach_or_leave() -> None:
    resolved = _resolved(BASE_PACK)

    assert resolved.statuses == {
        TELESCOPE: {OBSERVING, REPAIRING, RETIRED},
        CAMERA: frozenset(),
    }


def test_a_role_is_of_its_declared_type_or_left_open() -> None:
    resolved = _resolved(with_intents(ASK_ABOUT))

    assert resolved.intents[REPAIR_AND_RETURN.name].role_types == {
        SCOPE: TELESCOPE
    }
    assert resolved.intents[ASK_ABOUT.name].role_types == {SUBJECT: ANY}


def test_a_created_role_is_of_the_type_its_init_makes() -> None:
    resolved = _resolved(SYNTHETIC_PACK)

    assert resolved.intents[INSTALL_AND_ATTACH.name].role_types == {
        SCOPE: TELESCOPE,
        CAMERA_ROLE: CAMERA,
    }


def test_a_role_created_by_no_init_has_no_type() -> None:
    # The step creating the role runs a MUTATE, which the step fit check
    # refuses; the role is left without a type rather than given a wrong one.
    misfit = InitStep(
        REPAIR_TELESCOPE, creates=SCOPE, initiator=ASTRONOMER.name
    )
    intent = Intent("misfit", roles={}, steps=(misfit,))

    assert role_types(intent, BASE_PACK) == {}


def test_a_malformed_window_has_none_yet_starts_a_step_group() -> None:
    # `then` with no `after`: the step was meant for a later session, so it
    # is grouped apart, and no window is made up for it.
    halfway = replace(RETURN_STEP, after=None, then=FORCE, eta=None)
    intent = Intent(
        "halfway",
        roles={SCOPE: Existing(TELESCOPE)},
        steps=(REPAIR_STEP, halfway),
    )

    resolved = _resolved(with_intents(intent)).intents[intent.name]

    assert resolved.windows == (None, None)
    assert resolved.malformed == {1}
    assert resolved.step_groups == ((0,), (1,))


def test_a_window_on_the_first_step_is_malformed() -> None:
    intent = Intent(
        "too_soon", roles={SCOPE: Existing(TELESCOPE)}, steps=(RETURN_STEP,)
    )

    resolved = _resolved(with_intents(intent)).intents[intent.name]

    assert resolved.windows == (None,)
    assert resolved.malformed == {0}


def test_a_misfit_step_leaves_the_pack_resolvable() -> None:
    misfit = MutateStep(
        ATTACH_CAMERA, referent=SCOPE, initiator=ASTRONOMER.name
    )
    intent = Intent(
        "misfit", roles={SCOPE: Existing(TELESCOPE)}, steps=(misfit,)
    )

    resolved = _resolved(with_intents(intent))

    assert resolved.intents[intent.name].step_groups == ((0,),)
    assert (
        Framing(ASTRONOMER.name, STARGAZER.id)
        in resolved.framings[ATTACH_CAMERA]
    )
