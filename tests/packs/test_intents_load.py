import warnings
from collections.abc import Mapping
from dataclasses import replace

import pytest

from mbench.packs.checks.rules import Check
from mbench.packs.declared import (
    Behaviour,
    Existing,
    InitStep,
    Intent,
    MutateStep,
)
from mbench.packs.loader import load
from mbench.packs.spec import (
    LoadedInitStep,
    LoadedIntent,
    LoadedMutateStep,
    LoadedRole,
)
from tests.packs.base.behaviour import (
    ATTACH,
    BEHAVIOUR,
    CAMERA_ROLE,
    LOGBOOK,
    RETURN_FROM_REPAIR,
    SCOPE,
    SEND_FOR_REPAIR,
    SYNTHETIC_PACK,
    with_intents,
)
from tests.packs.base.errors import load_error
from tests.packs.base.pack import (
    ASTRONOMER,
    ATTACH_CAMERA,
    BASE_PACK,
    CAMERA,
    INSTALL_TELESCOPE,
    MOUNTED_ON,
    OBSERVATORY,
    REFOCUS_TELESCOPE,
    REPAIR_TELESCOPE,
    RETIRE_TELESCOPE,
    RETURN_TELESCOPE,
    TELESCOPE,
)

COMET = "COMET"
GHOST = "GHOST"
SPARE = "spare"


def test_the_synthetic_pack_loads_with_no_error_and_no_warning() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load(SYNTHETIC_PACK)


def test_the_loaded_pack_holds_every_intent_by_name() -> None:
    loaded = load(SYNTHETIC_PACK)

    assert list(loaded.intents) == [intent.name for intent in BEHAVIOUR.intents]


def test_an_intent_loads_with_its_roles_and_its_step() -> None:
    loaded = load(SYNTHETIC_PACK)

    scope_filter = f"{ATTACH.name}.{SCOPE}"

    assert loaded.intents[ATTACH.name] == LoadedIntent(
        ATTACH.name,
        roles={SCOPE: LoadedRole(TELESCOPE, filter=scope_filter)},
        steps=(
            LoadedInitStep(
                ATTACH_CAMERA,
                initiator=ASTRONOMER.name,
                creates=CAMERA_ROLE,
                links={MOUNTED_ON: SCOPE},
                filters={MOUNTED_ON: scope_filter},
            ),
        ),
    )


def test_a_step_loads_with_its_referent_and_source() -> None:
    loaded = load(SYNTHETIC_PACK)

    (step,) = loaded.intents[RETURN_FROM_REPAIR.name].steps
    assert step == LoadedMutateStep(
        RETURN_TELESCOPE,
        initiator=OBSERVATORY.name,
        referent=SCOPE,
        source=LOGBOOK,
    )


def test_an_intents_steps_load_in_the_order_written() -> None:
    # Each step writes a pair of its own, so all may share one session.
    order = (
        (REPAIR_TELESCOPE, SCOPE),
        (REFOCUS_TELESCOPE, SCOPE),
        (RETIRE_TELESCOPE, SPARE),
    )
    intent = Intent(
        "service",
        roles={SCOPE: Existing(TELESCOPE), SPARE: Existing(TELESCOPE)},
        steps=tuple(
            MutateStep(action, referent=role, initiator=ASTRONOMER.name)
            for action, role in order
        ),
    )

    loaded = load(with_intents(intent))

    assert loaded.intents["service"].steps == tuple(
        LoadedMutateStep(action, initiator=ASTRONOMER.name, referent=role)
        for action, role in order
    )


def test_a_pack_with_no_behaviour_block_loads_with_no_intents() -> None:
    assert BASE_PACK.behaviour is None
    assert load(BASE_PACK).intents == {}


def _on_scope(
    initiator: str = ASTRONOMER.name,
    source: str | None = None,
    referent: str = SCOPE,
) -> Intent:
    """The repair errand with its one step changed as given."""

    step = MutateStep(
        REPAIR_TELESCOPE, referent=referent, initiator=initiator, source=source
    )

    return replace(SEND_FOR_REPAIR, steps=(step,))


def _attaching(links: Mapping[str, str]) -> Intent:
    """The camera errand with its step's links as given."""

    step = InitStep(
        ATTACH_CAMERA,
        creates=CAMERA_ROLE,
        links=links,
        initiator=ASTRONOMER.name,
    )

    return replace(ATTACH, steps=(step,))


# Each name is one the pack declares, but as another kind, so the test fails
# if the names were checked against one pool.
UNDECLARED = [
    pytest.param(
        replace(SEND_FOR_REPAIR, roles={SCOPE: Existing(INSTALL_TELESCOPE)}),
        (SEND_FOR_REPAIR.name, SCOPE, INSTALL_TELESCOPE),
        id="role-type-an-action-type",
    ),
    pytest.param(
        _attaching({SCOPE: SCOPE}),
        (ATTACH.name, SCOPE),
        id="link-a-role",
    ),
    pytest.param(
        _on_scope(initiator=SCOPE),
        (SEND_FOR_REPAIR.name, SCOPE),
        id="initiator-a-role",
    ),
    pytest.param(
        _on_scope(source=ASTRONOMER.name),
        (SEND_FOR_REPAIR.name, ASTRONOMER.name),
        id="source-an-actor",
    ),
    pytest.param(
        _on_scope(referent=MOUNTED_ON),
        (SEND_FOR_REPAIR.name, MOUNTED_ON),
        id="referent-a-link",
    ),
    pytest.param(
        _attaching({MOUNTED_ON: ASTRONOMER.name}),
        (ATTACH.name, ASTRONOMER.name),
        id="linked-role-an-actor",
    ),
]


@pytest.mark.parametrize(("intent", "names"), UNDECLARED)
def test_a_name_an_intent_uses_but_the_pack_lacks_is_undeclared(
    intent: Intent, names: tuple[str, ...]
) -> None:
    error = load_error(with_intents(intent))

    (failure,) = error.failures
    assert error.checks == {Check.UNDECLARED_NAME}
    assert failure.names == names


def test_a_role_another_step_creates_is_declared() -> None:
    install_and_attach = Intent(
        "set_up",
        roles={},
        steps=(
            InitStep(
                INSTALL_TELESCOPE, creates=SCOPE, initiator=ASTRONOMER.name
            ),
            InitStep(
                ATTACH_CAMERA,
                creates=CAMERA_ROLE,
                links={MOUNTED_ON: SCOPE},
                initiator=ASTRONOMER.name,
            ),
        ),
    )

    assert "set_up" in load(with_intents(install_and_attach)).intents


def test_a_name_used_by_several_steps_of_an_intent_dangles_once() -> None:
    step = MutateStep(REPAIR_TELESCOPE, referent=SCOPE, initiator=GHOST)
    intent = replace(SEND_FOR_REPAIR, steps=(step, step))

    (failure,) = load_error(with_intents(intent)).failures

    assert failure.names == (SEND_FOR_REPAIR.name, GHOST)


def test_undeclared_names_stop_the_load_before_the_numbered_checks() -> None:
    unworded = replace(
        SYNTHETIC_PACK, wording=replace(SYNTHETIC_PACK.wording, verbs={})
    )
    dangling = replace(SEND_FOR_REPAIR, roles={SCOPE: Existing(COMET)})
    pack = replace(
        unworded, behaviour=Behaviour(intents=(dangling,), idle_range=(1, 1))
    )

    assert load_error(unworded).checks == {Check.WORDING_COMPLETE}
    assert load_error(pack).checks == {Check.UNDECLARED_NAME}


def test_two_intents_of_one_name_are_refused() -> None:
    twin = replace(RETURN_FROM_REPAIR, name=SEND_FOR_REPAIR.name)

    error = load_error(with_intents(SEND_FOR_REPAIR, twin))

    (failure,) = error.failures
    assert error.checks == {Check.DISTINCT_INTENT_NAMES}
    assert failure.names == (SEND_FOR_REPAIR.name,)


def test_a_role_both_declared_and_created_is_refused() -> None:
    step = InitStep(ATTACH_CAMERA, creates=SCOPE, initiator=ASTRONOMER.name)
    intent = Intent("clash", roles={SCOPE: Existing(CAMERA)}, steps=(step,))

    error = load_error(with_intents(intent))

    (failure,) = error.failures
    assert error.checks == {Check.ONE_DECLARATION_PER_ROLE}
    assert failure.names == ("clash", SCOPE)


def test_a_role_created_by_two_steps_is_refused() -> None:
    step = InitStep(INSTALL_TELESCOPE, creates=SCOPE, initiator=ASTRONOMER.name)
    intent = Intent("twice", roles={}, steps=(step, step))

    error = load_error(with_intents(intent))

    (failure,) = error.failures
    assert error.checks == {Check.ONE_DECLARATION_PER_ROLE}
    assert failure.names == ("twice", SCOPE)
