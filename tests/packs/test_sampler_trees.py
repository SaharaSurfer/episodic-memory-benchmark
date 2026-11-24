from dataclasses import replace
from decimal import Decimal
from typing import Any

from mbench.core.values.samplers import Block, ByValue, Choice, Range
from mbench.packs.declared import Pack, Rel, TypeBlock
from mbench.packs.loader import load
from mbench.packs.sampler_trees import (
    Copied,
    Given,
    Open,
    Start,
    leaves,
    starts,
)
from mbench.packs.spec import ByType, InitAction
from tests.packs.base.pack import (
    ATTACH_CAMERA,
    BASE_PACK,
    CAMERA,
    FINDER_LENS,
    INSTALL_TELESCOPE,
    LENS_KIND,
    MAGNIFICATION,
    MIRROR_SIZE,
    MODEL,
    MOUNTED_ON,
    OPTICS,
    TELESCOPE,
)
from tests.packs.base.samplers import (
    FOCAL_LENGTH,
    FOCAL_LENGTHS,
    REFOCUS,
    drawing_a_telescope_relation,
    with_init_sampler,
)
from tests.packs.base.values import (
    EXTREME,
    GIANT,
    HIGH,
    LARGE,
    LOW,
    PINHOLE,
    REFLECTOR,
    REFLEX,
    REFRACTOR,
    SMALL,
    FocalLength,
    Magnification,
)


def _init(name: str) -> InitAction:
    """The base pack's INIT of this name, as the loader derives it."""

    action = load(BASE_PACK).action_types[name]
    assert isinstance(action, InitAction)
    return action


# Taken from the loaded pack, so the INITs fix what the base pack declares.
INSTALL = _init(INSTALL_TELESCOPE)
ATTACH = _init(ATTACH_CAMERA)
FIXES = dict(INSTALL.fixes)
LONG_LENGTHS = Range(FocalLength, Decimal(1000), Decimal(1500), Decimal(100))


def _block(pack: Pack, name: str) -> TypeBlock:
    """The pack's type block of this name."""

    (block,) = (block for block in pack.types if block.name == name)
    return block


def _starts_of(
    pack: Pack, relation: str, every_branch: bool = False
) -> list[tuple[dict[str, Any], Start]]:
    """The telescope's INSTALL starts of a relation, reads as plain dicts."""

    return [
        (dict(read), start)
        for read, start in starts(
            pack,
            _block(pack, TELESCOPE),
            INSTALL,
            relation,
            every_branch=every_branch,
        )
    ]


def _camera_starts(
    pack: Pack, init: InitAction, relation: str
) -> list[tuple[dict[str, Any], Start]]:
    """The camera's INIT starts of a relation, reads as plain dicts."""

    return [
        (dict(read), start)
        for read, start in starts(pack, _block(pack, CAMERA), init, relation)
    ]


def _drawing_focus(sampler: Block[Any]) -> Pack:
    """The base pack whose telescope gains a focal length drawn so."""

    return drawing_a_telescope_relation(FOCAL_LENGTH, Rel(FocalLength), sampler)


def test_a_fixed_relation_starts_at_its_one_value() -> None:
    assert _starts_of(BASE_PACK, FINDER_LENS) == [
        (FIXES, Given(frozenset({REFLECTOR})))
    ]


def test_a_choice_starts_a_relation_at_its_list_or_pool() -> None:
    assert _starts_of(BASE_PACK, MIRROR_SIZE) == [
        (FIXES, Given(frozenset({SMALL, LARGE, GIANT})))
    ]


def test_a_range_starts_a_relation_anywhere_on_it() -> None:
    pack = _drawing_focus(FOCAL_LENGTHS)

    assert _starts_of(pack, FOCAL_LENGTH) == [(FIXES, Open(FOCAL_LENGTHS))]


def test_a_by_value_type_derivation_starts_at_its_values() -> None:
    # The camera also draws its optics, so the derivation is seen to win.
    pack = with_init_sampler(ATTACH_CAMERA, OPTICS, Choice((REFRACTOR,)))
    init = replace(
        ATTACH, derives={OPTICS: ByType(MOUNTED_ON, {TELESCOPE: REFLECTOR})}
    )

    assert _camera_starts(pack, init, OPTICS) == [
        ({}, Given(frozenset({REFLECTOR})))
    ]


def test_a_copied_relation_starts_copied_whatever_its_sampler() -> None:
    pack = with_init_sampler(ATTACH_CAMERA, OPTICS, Choice((REFRACTOR,)))

    assert _camera_starts(pack, ATTACH, OPTICS) == [({}, Copied())]


def test_a_by_value_starts_once_per_branch_with_the_value_read() -> None:
    sampler: ByValue[FocalLength] = ByValue(
        MIRROR_SIZE,
        {
            SMALL: FOCAL_LENGTHS,
            LARGE: LONG_LENGTHS,
            GIANT: Choice((_mm(2000),)),
        },
    )

    assert _starts_of(_drawing_focus(sampler), FOCAL_LENGTH) == [
        ({**FIXES, MIRROR_SIZE: SMALL}, Open(FOCAL_LENGTHS)),
        ({**FIXES, MIRROR_SIZE: LARGE}, Open(LONG_LENGTHS)),
        ({**FIXES, MIRROR_SIZE: GIANT}, Given(frozenset({_mm(2000)}))),
    ]


def test_a_by_value_on_a_fixed_relation_starts_only_by_its_branch() -> None:
    pack = _drawing_focus(_by_finder())

    assert _starts_of(pack, FOCAL_LENGTH) == [(FIXES, Open(FOCAL_LENGTHS))]


def test_every_branch_starts_by_branches_the_init_never_chooses() -> None:
    pack = _drawing_focus(_by_finder())

    assert _starts_of(pack, FOCAL_LENGTH, every_branch=True) == [
        ({**FIXES, FINDER_LENS: REFLECTOR}, Open(FOCAL_LENGTHS)),
        ({**FIXES, FINDER_LENS: REFRACTOR}, Given(frozenset({_mm(600)}))),
    ]


def test_a_by_value_on_a_drawn_relation_follows_its_pool_in_order() -> None:
    # The mirror is drawn from a pool of every size; the branches are
    # declared out of the pool's order, and the paths follow them.
    sampler: ByValue[Magnification] = ByValue(
        MIRROR_SIZE,
        {
            GIANT: Choice((EXTREME,)),
            SMALL: Choice((LOW,)),
            LARGE: Choice((HIGH,)),
        },
    )
    pack = with_init_sampler(INSTALL_TELESCOPE, MAGNIFICATION, sampler)

    assert _starts_of(pack, MAGNIFICATION) == [
        ({**FIXES, MIRROR_SIZE: size}, Given(frozenset({magnification})))
        for size, magnification in (
            (GIANT, EXTREME),
            (SMALL, LOW),
            (LARGE, HIGH),
        )
    ]


def test_a_by_value_on_an_open_ended_relation_takes_every_branch() -> None:
    sampler: ByValue[Magnification] = ByValue(
        FOCAL_LENGTH,
        {_mm(600): Choice((LOW,)), _mm(1200): Choice((HIGH,))},
    )
    pack = with_init_sampler(
        INSTALL_TELESCOPE,
        MAGNIFICATION,
        sampler,
        pack=_drawing_focus(FOCAL_LENGTHS),
    )

    assert _starts_of(pack, MAGNIFICATION) == [
        ({**FIXES, FOCAL_LENGTH: _mm(600)}, Given(frozenset({LOW}))),
        ({**FIXES, FOCAL_LENGTH: _mm(1200)}, Given(frozenset({HIGH}))),
    ]


def test_a_by_value_on_a_copied_relation_takes_every_branch() -> None:
    sampler = ByValue(
        OPTICS, {REFLECTOR: Choice((PINHOLE,)), REFRACTOR: Choice((REFLEX,))}
    )
    pack = with_init_sampler(ATTACH_CAMERA, MODEL, sampler)

    assert _camera_starts(pack, ATTACH, MODEL) == [
        ({OPTICS: REFLECTOR}, Given(frozenset({PINHOLE}))),
        ({OPTICS: REFRACTOR}, Given(frozenset({REFLEX}))),
    ]


def test_a_by_value_on_a_relation_read_on_its_path_takes_that_branch() -> None:
    inner: ByValue[Magnification] = ByValue(
        MIRROR_SIZE, {SMALL: Choice((LOW,)), LARGE: Choice((HIGH,))}
    )
    sampler: ByValue[Magnification] = ByValue(MIRROR_SIZE, {SMALL: inner})
    pack = with_init_sampler(INSTALL_TELESCOPE, MAGNIFICATION, sampler)

    assert _starts_of(pack, MAGNIFICATION) == [
        ({**FIXES, MIRROR_SIZE: SMALL}, Given(frozenset({LOW})))
    ]


def test_a_by_value_on_a_relation_the_type_lacks_starts_nothing() -> None:
    sampler: ByValue[Magnification] = ByValue(
        "eyepiece", {SMALL: Choice((LOW,))}
    )
    pack = with_init_sampler(INSTALL_TELESCOPE, MAGNIFICATION, sampler)

    assert _starts_of(pack, MAGNIFICATION) == []


def test_a_step_drawing_a_first_value_starts_nothing() -> None:
    sampler: ByValue[FocalLength] = ByValue(FINDER_LENS, {REFLECTOR: REFOCUS})

    assert _starts_of(_drawing_focus(sampler), FOCAL_LENGTH) == []


def test_a_relation_with_no_sampler_starts_nothing() -> None:
    samplers = {
        key: sampler
        for key, sampler in BASE_PACK.values.init_samplers.items()
        if key != (INSTALL_TELESCOPE, MIRROR_SIZE)
    }
    pack = replace(
        BASE_PACK, values=replace(BASE_PACK.values, init_samplers=samplers)
    )

    assert _starts_of(pack, MIRROR_SIZE) == []


def test_a_leaf_is_chosen_by_each_by_value_on_its_path_in_order() -> None:
    # The finder lens is fixed, so it chooses a branch; the lens kind is
    # fixed too, but read by no `ByValue`, so it chooses none.
    by_finder: ByValue[Magnification] = ByValue(
        FINDER_LENS, {REFLECTOR: Choice((LOW,)), REFRACTOR: Choice((HIGH,))}
    )
    sampler: ByValue[Magnification] = ByValue(
        MIRROR_SIZE,
        {SMALL: by_finder, LARGE: Choice((HIGH,)), GIANT: Choice((EXTREME,))},
    )
    block = _block(BASE_PACK, TELESCOPE)

    assert LENS_KIND in FIXES
    assert [
        (dict(read), chosen_by, leaf)
        for read, chosen_by, leaf in leaves(
            sampler, FIXES, BASE_PACK, block, INSTALL
        )
    ] == [
        ({**FIXES, MIRROR_SIZE: SMALL}, (SMALL, REFLECTOR), Choice((LOW,))),
        ({**FIXES, MIRROR_SIZE: LARGE}, (LARGE,), Choice((HIGH,))),
        ({**FIXES, MIRROR_SIZE: GIANT}, (GIANT,), Choice((EXTREME,))),
    ]


def _by_finder() -> ByValue[FocalLength]:
    """Focal lengths by the finder lens, the INIT fixing a reflector."""

    return ByValue(
        FINDER_LENS,
        {REFLECTOR: FOCAL_LENGTHS, REFRACTOR: Choice((_mm(600),))},
    )


def _mm(length: int) -> FocalLength:
    """A focal length of so many millimetres."""

    return FocalLength(Decimal(length))
