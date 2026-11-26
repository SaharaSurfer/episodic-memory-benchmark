from dataclasses import replace

import pytest

from mbench.core.folds.registry import Entry, Registry, Stamped
from mbench.core.legality.role_filters import Verdict, judge
from mbench.core.records.frozen import freeze
from mbench.core.records.ids import NodeId
from mbench.packs.checks.rules import Check
from mbench.packs.declared import (
    ANY,
    AnyType,
    Existing,
    Intent,
    MutateStep,
    Where,
    live,
    no_live_linked,
    of,
    value,
)
from mbench.packs.loader import load
from mbench.packs.spec import Linker, LoadedRole, RoleFilter
from tests.packs.base.behaviour import (
    ATTACH,
    CAMERA_ROLE,
    INSTALL_AND_ATTACH,
    RETURN_FROM_REPAIR,
    SCOPE,
    SEND_FOR_REPAIR,
    SYNTHETIC_PACK,
    with_intents,
)
from tests.packs.base.errors import load_error
from tests.packs.base.pack import (
    ASTRONOMER,
    CAMERA,
    CONDITION,
    INSTALL_TELESCOPE,
    LENS_KIND,
    MIRROR_SIZE,
    MOUNTED_ON,
    OPTICS,
    REPAIR_TELESCOPE,
    TELESCOPE,
)
from tests.packs.base.values import (
    GIANT,
    OBSERVING,
    REFLECTOR,
    REFRACTOR,
    REPAIRING,
    LensKind,
)

GHOST = "ghost"
SCOPE_FILTER = f"{SEND_FOR_REPAIR.name}.{SCOPE}"
CAMERA_ON_IT = Linker(CAMERA, MOUNTED_ON)


def _filtering(where: Where, entity_type: str | AnyType = TELESCOPE) -> Intent:
    """The repair errand with its scope role filtered as given."""

    return replace(
        SEND_FOR_REPAIR, roles={SCOPE: Existing(entity_type, where=where)}
    )


def _loaded_filter(intent: Intent, role: str = SCOPE) -> RoleFilter:
    """The filter the loader derives for the intent's role."""

    return load(with_intents(intent)).role_filters[f"{intent.name}.{role}"]


def _with_camera_role(where: Where) -> Intent:
    """An errand with a scope, then a camera role filtered as given."""

    return Intent(
        "inspect_camera",
        roles={
            SCOPE: Existing(TELESCOPE),
            CAMERA_ROLE: Existing(CAMERA, where=where),
        },
        steps=(
            MutateStep(
                REPAIR_TELESCOPE, referent=SCOPE, initiator=ASTRONOMER.name
            ),
        ),
    )


def _telescope(lens: LensKind) -> Entry:
    """A telescope in use with the lens kind given."""

    return Entry(
        TELESCOPE,
        NodeId("scope1"),
        {LENS_KIND: Stamped(lens, 1), CONDITION: Stamped(OBSERVING, 1)},
    )


@pytest.mark.parametrize(
    ("where", "expected"),
    [
        pytest.param(
            live, RoleFilter(SCOPE_FILTER, TELESCOPE, live=True), id="live"
        ),
        pytest.param(
            value(CONDITION, OBSERVING, REPAIRING),
            RoleFilter(
                SCOPE_FILTER,
                TELESCOPE,
                values={CONDITION: frozenset({OBSERVING, REPAIRING})},
            ),
            id="value-of-a-status-set",
        ),
        pytest.param(
            no_live_linked(CAMERA, MOUNTED_ON),
            RoleFilter(
                SCOPE_FILTER, TELESCOPE, no_live_linkers=(CAMERA_ON_IT,)
            ),
            id="no-live-linker",
        ),
    ],
)
def test_a_condition_alone_loads_into_its_field(
    where: Where, expected: RoleFilter
) -> None:
    assert _loaded_filter(_filtering(where)) == expected


def test_an_of_condition_loads_into_its_field() -> None:
    intent = _with_camera_role(of(SCOPE))

    assert _loaded_filter(intent, CAMERA_ROLE) == RoleFilter(
        f"{intent.name}.{CAMERA_ROLE}", CAMERA, of=SCOPE
    )


def test_a_join_of_every_condition_loads_into_one_filter() -> None:
    where = (
        live
        & value(OPTICS, REFLECTOR)
        & no_live_linked(CAMERA, MOUNTED_ON)
        & of(SCOPE)
    )
    intent = _with_camera_role(where)

    assert _loaded_filter(intent, CAMERA_ROLE) == RoleFilter(
        f"{intent.name}.{CAMERA_ROLE}",
        CAMERA,
        values={OPTICS: frozenset({REFLECTOR})},
        live=True,
        no_live_linkers=(CAMERA_ON_IT,),
        of=SCOPE,
    )


def test_the_synthetic_pack_holds_a_filter_per_filtered_role_only() -> None:
    loaded = load(SYNTHETIC_PACK)

    assert set(loaded.role_filters) == {
        f"{RETURN_FROM_REPAIR.name}.{SCOPE}",
        f"{ATTACH.name}.{SCOPE}",
        f"{INSTALL_AND_ATTACH.name}.{SCOPE}",
    }


def test_a_loaded_role_with_no_filter_names_none() -> None:
    roles = load(SYNTHETIC_PACK).intents[SEND_FOR_REPAIR.name].roles

    assert roles[SCOPE].filter is None


def test_two_ofs_cannot_be_joined() -> None:
    with pytest.raises(ValueError, match=f"two roles: {SCOPE}, {GHOST}"):
        of(SCOPE) & of(GHOST)


def test_one_relation_cannot_be_named_twice_in_a_join() -> None:
    with pytest.raises(ValueError, match=f"twice: .*{LENS_KIND}"):
        value(LENS_KIND, REFRACTOR) & live & value(LENS_KIND, REFLECTOR)


def test_a_relation_holding_no_value_is_refused() -> None:
    with pytest.raises(ValueError, match=LENS_KIND):
        value(LENS_KIND)


# Each name but a role's type is one the pack declares, but as another kind,
# so the test fails if the names were checked against the wrong pool.
UNDECLARED = [
    pytest.param(
        _filtering(value(OPTICS, REFRACTOR)),
        (SEND_FOR_REPAIR.name, SCOPE, OPTICS),
        id="relation-of-another-type",
    ),
    pytest.param(
        _filtering(value(LENS_KIND, GIANT)),
        (SEND_FOR_REPAIR.name, SCOPE, LENS_KIND, repr(GIANT)),
        id="value-outside-the-class",
    ),
    pytest.param(
        _filtering(no_live_linked(LENS_KIND, MOUNTED_ON)),
        (SEND_FOR_REPAIR.name, SCOPE, LENS_KIND),
        id="linking-type",
    ),
    pytest.param(
        _filtering(no_live_linked(TELESCOPE, MOUNTED_ON)),
        (SEND_FOR_REPAIR.name, SCOPE, TELESCOPE, MOUNTED_ON),
        id="link-the-linking-type-lacks",
    ),
    pytest.param(
        _filtering(of(ASTRONOMER.name)),
        (SEND_FOR_REPAIR.name, SCOPE, ASTRONOMER.name),
        id="of-an-undeclared-role",
    ),
    pytest.param(
        _filtering(of(SCOPE)),
        (SEND_FOR_REPAIR.name, SCOPE, SCOPE),
        id="of-itself",
    ),
    pytest.param(
        _filtering(value(MOUNTED_ON, REFRACTOR), entity_type=ANY),
        (SEND_FOR_REPAIR.name, SCOPE, MOUNTED_ON),
        id="relation-no-type-holds",
    ),
    pytest.param(
        _filtering(value(MIRROR_SIZE, REFRACTOR), entity_type=ANY),
        (SEND_FOR_REPAIR.name, SCOPE, MIRROR_SIZE, repr(REFRACTOR)),
        id="value-no-type-holds",
    ),
    pytest.param(
        _filtering(value(LENS_KIND, GIANT), entity_type=INSTALL_TELESCOPE),
        (SEND_FOR_REPAIR.name, SCOPE, INSTALL_TELESCOPE),
        id="type-alone-not-its-filters-values",
    ),
    pytest.param(
        Intent(
            "inspect_camera",
            roles={
                CAMERA_ROLE: Existing(CAMERA, where=of(SCOPE)),
                SCOPE: Existing(TELESCOPE),
            },
            steps=SEND_FOR_REPAIR.steps,
        ),
        ("inspect_camera", CAMERA_ROLE, SCOPE),
        id="of-a-role-declared-later",
    ),
]


@pytest.mark.parametrize(("intent", "names"), UNDECLARED)
def test_a_name_a_filter_uses_but_the_pack_lacks_is_undeclared(
    intent: Intent, names: tuple[str, ...]
) -> None:
    error = load_error(with_intents(intent))

    (failure,) = error.failures
    assert error.checks == {Check.UNDECLARED_NAME}
    assert failure.names == names


def test_an_open_typed_roles_filter_loads_with_no_type() -> None:
    intent = _filtering(value(LENS_KIND, REFRACTOR), entity_type=ANY)

    loaded = load(with_intents(intent))

    assert loaded.intents[intent.name].roles == {
        SCOPE: LoadedRole(None, filter=SCOPE_FILTER)
    }
    assert loaded.role_filters[SCOPE_FILTER] == RoleFilter(
        SCOPE_FILTER,
        None,
        values={LENS_KIND: frozenset({REFRACTOR})},
    )


def test_judge_reads_a_loaded_filter_as_its_declaration_does() -> None:
    pack = load(with_intents(_filtering(value(LENS_KIND, REFRACTOR))))
    role_filter = pack.role_filters[SCOPE_FILTER]

    def verdict(entry: Entry) -> Verdict:
        """The filter's verdict on the entry, alone in the world."""

        world = Registry(freeze({entry.id: entry}))
        return judge(role_filter, entry, world, pack)

    assert verdict(_telescope(REFRACTOR)) is Verdict.PASS
    assert verdict(_telescope(REFLECTOR)) is Verdict.FAIL


def test_legality_reads_the_relations_of_a_loaded_filter() -> None:
    unfiltered = load(with_intents(SEND_FOR_REPAIR))
    filtered = load(with_intents(_filtering(value(MIRROR_SIZE, GIANT))))

    assert MIRROR_SIZE not in unfiltered.relations_legality_reads[TELESCOPE]
    assert MIRROR_SIZE in filtered.relations_legality_reads[TELESCOPE]
