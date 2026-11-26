from dataclasses import replace

import pytest

from mbench.core.records.log import CONTEST, READ
from mbench.packs.checks.rules import Check
from mbench.packs.declared import Pack, Rel, TypeBlock
from tests.packs.base.errors import load_error
from tests.packs.base.pack import (
    ATTACH_CAMERA,
    BASE_PACK,
    CAMERA_BLOCK,
    LENS_KIND,
    REFOCUS_TELESCOPE,
    RETIRE_TELESCOPE,
    RETURN_TELESCOPE,
    TELESCOPE_BLOCK,
)
from tests.packs.base.values import LensKind
from tests.packs.base.wording import worded

(ATTACH,) = CAMERA_BLOCK.inits


def _with_blocks(telescope: TypeBlock, camera: TypeBlock) -> Pack:
    """The base pack with these two type blocks."""

    return worded(replace(BASE_PACK, types=(telescope, camera)))


def _with_camera_init_named(name: str) -> Pack:
    """The base pack whose camera INIT, with its samplers, has this name."""

    camera = replace(CAMERA_BLOCK, inits=(replace(ATTACH, name=name),))
    # The samplers are keyed by the INIT's name, so they follow it.
    init_samplers = {
        (name if init == ATTACH_CAMERA else init, relation): sampler
        for (init, relation), sampler in BASE_PACK.values.init_samplers.items()
    }

    return worded(
        replace(
            BASE_PACK,
            types=(TELESCOPE_BLOCK, camera),
            values=replace(BASE_PACK.values, init_samplers=init_samplers),
        )
    )


def _with_telescope_move_renamed(old: str, new: str) -> Pack:
    """The base pack whose telescope move of the old name has the new one."""

    moves = tuple(
        replace(move, name=new) if move.name == old else move
        for move in TELESCOPE_BLOCK.status_moves
    )
    telescope = replace(TELESCOPE_BLOCK, status_moves=moves)

    return _with_blocks(telescope, CAMERA_BLOCK)


def _with_lens_kind_extended_by(name: str) -> Pack:
    """The base pack whose telescope lens kind has a MUTATE of this name."""

    relations = {
        **TELESCOPE_BLOCK.relations,
        LENS_KIND: Rel(LensKind, extended_by=name),
    }
    telescope = replace(TELESCOPE_BLOCK, relations=relations)

    return _with_blocks(telescope, CAMERA_BLOCK)


def _with_camera_init_doubled() -> Pack:
    """The base pack whose camera has its one INIT twice."""

    camera = replace(CAMERA_BLOCK, inits=(ATTACH, ATTACH))

    return _with_blocks(TELESCOPE_BLOCK, camera)


def _with_telescope_moves_named(name: str) -> Pack:
    """The base pack whose telescope moves all have this one name."""

    moves = tuple(
        replace(move, name=name) for move in TELESCOPE_BLOCK.status_moves
    )
    telescope = replace(TELESCOPE_BLOCK, status_moves=moves)

    return _with_blocks(telescope, CAMERA_BLOCK)


# Per mistake, a pack holding it and the ActionType name it misuses.
BROKEN_PACKS = [
    pytest.param(_with_camera_init_named(READ), READ, id="init-named-read"),
    pytest.param(
        _with_telescope_move_renamed(RETURN_TELESCOPE, CONTEST),
        CONTEST,
        id="move-named-contest",
    ),
    pytest.param(
        _with_lens_kind_extended_by(REFOCUS_TELESCOPE),
        REFOCUS_TELESCOPE,
        id="two-extended-by-of-one-name",
    ),
    pytest.param(
        _with_telescope_move_renamed(RETIRE_TELESCOPE, ATTACH_CAMERA),
        ATTACH_CAMERA,
        id="a-move-and-an-init-of-one-name",
    ),
    pytest.param(
        _with_camera_init_doubled(), ATTACH_CAMERA, id="two-inits-of-one-name"
    ),
    # Both shared and the core's, the name is still reported once.
    pytest.param(
        _with_telescope_moves_named(READ), READ, id="a-core-name-given-twice"
    ),
]


@pytest.mark.parametrize(("pack", "name"), BROKEN_PACKS)
def test_a_shared_or_core_action_type_name_fails_only_its_check(
    pack: Pack, name: str
) -> None:
    error = load_error(pack)

    (failure,) = error.failures
    assert error.checks == {Check.DISTINCT_ACTION_TYPE_NAMES}
    assert failure.names == (name,)
