from dataclasses import replace

import pytest

from mbench.packs.checks import Check
from mbench.packs.declared import (
    Alt,
    Created,
    Each,
    EventStep,
    Existing,
    Intent,
    Role,
    Unchecked,
    live,
    of,
    one_of,
    unchecked,
    value,
)
from mbench.packs.loader import load
from mbench.packs.spec import LoadedIntentStep, LoadedOneOf, RoleFilter
from tests.packs.base.behaviour import (
    CAMERA_ROLE,
    INSTALL_AND_ATTACH,
    SCOPE,
    SYNTHETIC_PACK,
    with_intents,
)
from tests.packs.base.errors import load_error
from tests.packs.base.loaded import loaded_event_step
from tests.packs.base.pack import (
    ASTRONOMER,
    ATTACH_CAMERA,
    CAMERA,
    INSTALL_TELESCOPE,
    LENS_KIND,
    MOUNTED_ON,
    OPTICS,
    REPAIR_TELESCOPE,
    TELESCOPE,
)
from tests.packs.base.values import REFLECTOR, REFRACTOR

CREATED_FILTER = f"{INSTALL_AND_ATTACH.name}.{SCOPE}"
SPARE = "spare"
NEIGHBOUR = "neighbour"

# The filter the command can't carry: it reads another role's binding, or
# the role binds every match.
UNNAMEABLE = [
    pytest.param(Existing(TELESCOPE, where=of(SPARE)), id="of"),
    pytest.param(Each(TELESCOPE, where=live), id="each"),
    pytest.param(Each(TELESCOPE), id="each-unfiltered"),
]


def _one_of(step: LoadedIntentStep) -> LoadedOneOf:
    """The step, which the test knows is a `one_of`."""

    assert isinstance(step, LoadedOneOf)

    return step


def _attach_step(link_role: str | Unchecked = SCOPE) -> EventStep:
    """The astronomer mounts a new camera on the role's telescope."""

    return EventStep(
        ATTACH_CAMERA,
        creates=CAMERA_ROLE,
        links={MOUNTED_ON: link_role},
        initiator=ASTRONOMER.name,
    )


def _attaching(scope: Role, *, opted_out: bool = False) -> Intent:
    """An errand mounting a camera on the scope role, checked or not."""

    link_role = unchecked(SCOPE) if opted_out else SCOPE

    return Intent(
        "mount_camera",
        roles={SPARE: Existing(CAMERA), SCOPE: scope},
        steps=(_attach_step(link_role),),
    )


def _repairing(neighbour: Role) -> Intent:
    """An errand repairing a telescope, its step linked to the neighbour."""

    return Intent(
        "repair_beside",
        roles={
            SPARE: Existing(CAMERA),
            SCOPE: Existing(TELESCOPE),
            NEIGHBOUR: neighbour,
        },
        steps=(
            EventStep(
                REPAIR_TELESCOPE,
                referent=SCOPE,
                links={MOUNTED_ON: NEIGHBOUR},
                initiator=ASTRONOMER.name,
            ),
        ),
    )


def _creating(scope: Created) -> Intent:
    """The install-and-attach arc, its created telescope filtered as given."""

    return replace(INSTALL_AND_ATTACH, roles={SCOPE: scope})


def test_a_link_to_a_role_with_no_filter_names_none() -> None:
    intent = _attaching(Existing(TELESCOPE))

    loaded = load(with_intents(intent))

    step = loaded_event_step(loaded.intents[intent.name].steps[0])
    assert step.filters == {}


def test_a_created_roles_filter_is_typed_by_the_init_creating_it() -> None:
    loaded = load(SYNTHETIC_PACK)

    assert loaded.role_filters[CREATED_FILTER] == RoleFilter(
        CREATED_FILTER, TELESCOPE, live=True
    )


def test_a_later_init_step_names_the_created_roles_filter() -> None:
    loaded = load(SYNTHETIC_PACK)

    step = loaded_event_step(loaded.intents[INSTALL_AND_ATTACH.name].steps[1])

    assert step.filters == {MOUNTED_ON: CREATED_FILTER}


def test_a_created_role_is_no_role_a_binding_fills() -> None:
    loaded = load(SYNTHETIC_PACK)

    assert loaded.intents[INSTALL_AND_ATTACH.name].roles == {}


def test_a_created_roles_value_filter_loads() -> None:
    intent = _creating(Created(where=value(LENS_KIND, REFRACTOR)))

    loaded = load(with_intents(intent))

    assert loaded.role_filters[CREATED_FILTER] == RoleFilter(
        CREATED_FILTER, TELESCOPE, values={LENS_KIND: frozenset({REFRACTOR})}
    )


def test_a_created_roles_filter_on_a_relation_its_type_lacks_is_refused() -> (
    None
):
    intent = _creating(Created(where=value(OPTICS, REFLECTOR)))

    error = load_error(with_intents(intent))

    (failure,) = error.failures
    assert error.checks == {Check.UNDECLARED_NAME}
    assert failure.names == (intent.name, SCOPE, OPTICS)


def test_a_created_entry_for_a_role_no_step_creates_is_refused() -> None:
    intent = replace(
        INSTALL_AND_ATTACH,
        roles={SCOPE: Created(where=live), SPARE: Created(where=live)},
    )

    error = load_error(with_intents(intent))

    (failure,) = error.failures
    assert error.checks == {Check.UNDECLARED_NAME}
    assert failure.names == (intent.name, SPARE)


def test_a_role_created_in_an_alternative_carries_its_filter() -> None:
    install = EventStep(
        INSTALL_TELESCOPE, creates=SCOPE, initiator=ASTRONOMER.name
    )
    intent = Intent(
        "maybe_install",
        roles={SCOPE: Created(where=live)},
        steps=(one_of((Alt((install, _attach_step())),)),),
    )

    loaded = load(with_intents(intent))

    (alternative,) = _one_of(loaded.intents[intent.name].steps[0]).alternatives
    assert loaded.role_filters[f"{intent.name}.{SCOPE}"].entity_type == (
        TELESCOPE
    )
    assert loaded_event_step(alternative.steps[1]).filters == {
        MOUNTED_ON: f"{intent.name}.{SCOPE}"
    }


def test_an_unchecked_link_loads_and_names_no_filter() -> None:
    intent = _attaching(Existing(TELESCOPE, where=live), opted_out=True)

    loaded = load(with_intents(intent))

    step = loaded_event_step(loaded.intents[intent.name].steps[0])
    assert step.links == {MOUNTED_ON: SCOPE}
    assert step.filters == {}


@pytest.mark.parametrize(
    "neighbour",
    [pytest.param(Existing(TELESCOPE, where=live), id="live"), *UNNAMEABLE],
)
def test_a_mutate_steps_link_names_no_filter_and_is_never_refused(
    neighbour: Role,
) -> None:
    intent = _repairing(neighbour)

    loaded = load(with_intents(intent))

    step = loaded_event_step(loaded.intents[intent.name].steps[0])
    assert step.filters == {}


@pytest.mark.parametrize("scope", UNNAMEABLE)
def test_an_init_link_whose_filter_cant_be_named_is_refused(
    scope: Role,
) -> None:
    intent = _attaching(scope)

    error = load_error(with_intents(intent))

    (failure,) = error.failures
    assert error.checks == {Check.ENDPOINT_FILTER_NAMEABLE}
    assert failure.names == (intent.name, "step 0", MOUNTED_ON)


@pytest.mark.parametrize("scope", UNNAMEABLE)
def test_an_unchecked_init_link_whose_filter_cant_be_named_passes(
    scope: Role,
) -> None:
    intent = _attaching(scope, opted_out=True)

    loaded = load(with_intents(intent))

    step = loaded_event_step(loaded.intents[intent.name].steps[0])
    assert step.filters == {}


def test_a_created_roles_filter_using_of_is_refused_on_an_init_link() -> None:
    intent = replace(
        INSTALL_AND_ATTACH,
        roles={SPARE: Existing(CAMERA), SCOPE: Created(where=of(SPARE))},
    )

    error = load_error(with_intents(intent))

    (failure,) = error.failures
    assert error.checks == {Check.ENDPOINT_FILTER_NAMEABLE}
    assert failure.names == (intent.name, "step 1", MOUNTED_ON)


def test_an_init_link_in_an_alternative_is_refused_where_it_sits() -> None:
    intent = Intent(
        "maybe_mount",
        roles={SCOPE: Each(TELESCOPE)},
        steps=(one_of((Alt((_attach_step(),)),)),),
    )

    error = load_error(with_intents(intent))

    (failure,) = error.failures
    assert error.checks == {Check.ENDPOINT_FILTER_NAMEABLE}
    assert failure.names == (
        intent.name,
        "step 0",
        "alternative 0",
        "step 0",
        MOUNTED_ON,
    )
