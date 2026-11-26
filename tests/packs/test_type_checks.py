import warnings
from dataclasses import replace

import pytest

from mbench.packs.checks.rules import Check, Failure, PackLoadWarning
from mbench.packs.declared import Pack, TypeBlock
from mbench.packs.loader import load
from tests.packs.base.errors import load_error
from tests.packs.base.pack import (
    ATTACH_CAMERA,
    BASE_PACK,
    CAMERA,
    CAMERA_BLOCK,
    TELESCOPE_BLOCK,
)
from tests.packs.base.wording import worded


def _with_camera_uninitialised(camera: TypeBlock) -> Pack:
    """The base pack whose camera, built from this block, has no INIT."""

    # The camera's INIT goes, so its samplers would name nothing.
    init_samplers = {
        key: sampler
        for key, sampler in BASE_PACK.values.init_samplers.items()
        if key[0] != ATTACH_CAMERA
    }

    return worded(
        replace(
            BASE_PACK,
            types=(TELESCOPE_BLOCK, replace(camera, inits=())),
            values=replace(BASE_PACK.values, init_samplers=init_samplers),
        )
    )


def test_a_type_with_no_anchor_fails_only_the_anchor_check() -> None:
    camera = replace(CAMERA_BLOCK, anchor=())

    pack = worded(replace(BASE_PACK, types=(TELESCOPE_BLOCK, camera)))

    error = load_error(pack)

    (failure,) = error.failures
    assert error.checks == {Check.ANCHOR_ON_EVERY_TYPE}
    assert failure.names == (CAMERA,)


def test_a_type_with_no_init_warns_and_still_loads() -> None:
    with pytest.warns(PackLoadWarning) as caught:
        loaded = load(_with_camera_uninitialised(CAMERA_BLOCK))

    (warning,) = caught
    message = warning.message
    assert isinstance(message, PackLoadWarning)
    assert message.failure == Failure(Check.INIT_ON_EVERY_TYPE, (CAMERA,))
    assert CAMERA in str(message)
    # The warning points at the line loading the pack, not into the loader.
    assert warning.filename == __file__
    assert CAMERA in loaded.entity_types


def test_an_error_stops_the_load_before_any_warning() -> None:
    camera = replace(CAMERA_BLOCK, anchor=())

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        load_error(_with_camera_uninitialised(camera))

    assert caught == []
