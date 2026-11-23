from collections.abc import Mapping
from dataclasses import replace

import pytest

from mbench.core.values.protocol import ValueClass
from mbench.core.values.samplers import Choice
from mbench.packs.checks import Check, PackLoadError
from mbench.packs.declared import Fixed, Move, Pack, Provenance, Sampled
from mbench.packs.loader import load
from tests.packs.base.pack import (
    BASE_PACK,
    CAMERA_BLOCK,
    CONDITION,
    INSTALL_TELESCOPE,
    LENS_KIND,
    MOUNT_CODE,
    RETURN_TELESCOPE,
    TELESCOPE,
    TELESCOPE_BLOCK,
)
from tests.packs.base.values import OBSERVING, REFLECTOR, REFRACTOR

HOUSED_IN = "housedIn"
(INSTALL,) = TELESCOPE_BLOCK.inits
(RETURN,) = (
    move for move in TELESCOPE_BLOCK.status_moves if move.name == RETURN_TELESCOPE
)


def _with_provenance(provenance: Mapping[str, Provenance]) -> Pack:
    """The base pack whose telescope INIT has these provenances."""

    init = replace(INSTALL, provenance=provenance)
    telescope = replace(TELESCOPE_BLOCK, inits=(init,))

    return replace(BASE_PACK, types=(telescope, CAMERA_BLOCK))


def _with_lens_kind_sampler() -> Pack:
    """The base pack whose telescope INIT also has a lens kind sampler."""

    values = BASE_PACK.values
    init_samplers = {
        **values.init_samplers,
        (INSTALL_TELESCOPE, LENS_KIND): Choice((REFRACTOR, REFLECTOR)),
    }

    return replace(
        BASE_PACK, values=replace(values, init_samplers=init_samplers)
    )


def _with_moves(*moves: Move) -> Pack:
    """The base pack whose telescope has only these status moves."""

    telescope = replace(TELESCOPE_BLOCK, status_moves=moves)

    return replace(BASE_PACK, types=(telescope, CAMERA_BLOCK))


def _without_status(
    moves: tuple[Move, ...] = (), entry: ValueClass | None = None
) -> Pack:
    """The base pack whose telescope's condition is a fixed plain relation."""

    init = replace(
        INSTALL,
        entry=entry,
        provenance={**INSTALL.provenance, CONDITION: Fixed(OBSERVING)},
    )
    telescope = replace(
        TELESCOPE_BLOCK, status=None, status_moves=moves, inits=(init,)
    )

    return replace(BASE_PACK, types=(telescope, CAMERA_BLOCK))


# Per broken recipe, a pack holding it, and the names its failure holds.
BROKEN_RECIPES = [
    pytest.param(
        _with_provenance(
            {
                name: provenance
                for name, provenance in INSTALL.provenance.items()
                if name != LENS_KIND
            }
        ),
        (INSTALL_TELESCOPE, LENS_KIND),
        id="relation-with-no-provenance",
    ),
    pytest.param(
        _with_provenance({**INSTALL.provenance, LENS_KIND: Sampled()}),
        (INSTALL_TELESCOPE, LENS_KIND),
        id="sampled-relation-with-no-sampler",
    ),
    pytest.param(
        _with_lens_kind_sampler(),
        (INSTALL_TELESCOPE, LENS_KIND),
        id="sampler-for-a-fixed-relation",
    ),
    pytest.param(
        _with_provenance({**INSTALL.provenance, CONDITION: Fixed(OBSERVING)}),
        (INSTALL_TELESCOPE, CONDITION),
        id="status-relation-also-given-a-provenance",
    ),
    pytest.param(
        replace(
            BASE_PACK,
            types=(
                replace(TELESCOPE_BLOCK, inits=(replace(INSTALL, entry=None),)),
                CAMERA_BLOCK,
            ),
        ),
        (INSTALL_TELESCOPE, CONDITION),
        id="init-with-no-entry-status",
    ),
    pytest.param(
        _without_status(entry=OBSERVING),
        (INSTALL_TELESCOPE,),
        id="entry-status-on-a-type-without-a-status",
    ),
    pytest.param(
        _without_status(moves=(RETURN,)),
        (TELESCOPE, RETURN_TELESCOPE),
        id="status-move-on-a-type-without-a-status",
    ),
    pytest.param(
        _with_moves(
            replace(RETURN, gate={CONDITION: frozenset({OBSERVING})}),
        ),
        (TELESCOPE, RETURN_TELESCOPE, CONDITION),
        id="move-gate-on-the-status-relation",
    ),
]


def _load_error(pack: Pack) -> PackLoadError:
    """The error loading the pack raises."""

    with pytest.raises(PackLoadError) as raised:
        load(pack)

    return raised.value


@pytest.mark.parametrize(("pack", "names"), BROKEN_RECIPES)
def test_a_broken_recipe_fails_only_the_recipe_check_and_is_named(
    pack: Pack, names: tuple[str, ...]
) -> None:
    error = _load_error(pack)

    (failure,) = error.failures
    assert error.checks == {Check.ONE_RECIPE_PER_RELATION}
    assert failure.names == names


def test_a_type_without_a_status_and_its_moves_loads() -> None:
    load(_without_status())


def test_a_move_with_only_its_source_statuses_loads() -> None:
    load(_with_moves(RETURN))


def test_an_init_naming_none_of_its_types_links_loads() -> None:
    # The telescope gains a link its INIT neither names nor copies.
    telescope = replace(
        TELESCOPE_BLOCK, links={HOUSED_IN: frozenset({TELESCOPE})}
    )

    load(replace(BASE_PACK, types=(telescope, CAMERA_BLOCK)))


def test_every_broken_recipe_of_one_pack_is_reported_once() -> None:
    pack = _with_provenance(
        {
            name: provenance
            for name, provenance in INSTALL.provenance.items()
            if name != MOUNT_CODE
        }
        | {CONDITION: Fixed(OBSERVING)}
    )

    # The dropped mount code also leaves its sampler unmatched, which must
    # not report it a second time.
    assert [failure.names for failure in _load_error(pack).failures] == [
        (INSTALL_TELESCOPE, CONDITION),
        (INSTALL_TELESCOPE, MOUNT_CODE),
    ]
