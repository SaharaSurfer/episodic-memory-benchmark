from dataclasses import replace

from mbench.core.folds.registry import true_value
from mbench.core.legality.predicate import Refusal
from mbench.core.log_builder import LogBuilder
from mbench.core.records.commands import InitCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import AcceptedCommand, InitEvent
from mbench.core.values.factory import Factory, FillRefusal
from mbench.packs.declared import Init, Sampled
from mbench.packs.loader import load
from mbench.packs.spec import ByType, Copy, CopyLink, EntityType, InitAction
from tests.packs.base.pack import (
    ASTRONOMER,
    ATTACH_CAMERA,
    ATTACH_GATE,
    BASE_PACK,
    CAMERA,
    CAMERA_BLOCK,
    INSTALL_TELESCOPE,
    LENS_KIND,
    MODEL,
    MOUNTED_ON,
    OPTICS,
    TELESCOPE,
    TELESCOPE_BLOCK,
)
from tests.packs.base.values import (
    REFLECTOR,
    REFRACTOR,
    CameraModel,
    LensKind,
)
from tests.packs.base.wording import worded

LOADED = load(BASE_PACK)
COPIED_FROM = "copiedFrom"
CLONE_CAMERA = "CLONE_CAMERA"


def _created_id(outcome: AcceptedCommand | Refusal | FillRefusal) -> NodeId:
    """The id of the entity the accepted INIT creates."""

    assert isinstance(outcome, AcceptedCommand)
    event = outcome.records[0]
    assert isinstance(event, InitEvent)

    return event.new_id


def test_a_blocks_links_load_with_their_target_types() -> None:
    assert LOADED.entity_types[CAMERA] == EntityType(
        CAMERA,
        relations={MODEL: CameraModel, OPTICS: LensKind},
        links={MOUNTED_ON: frozenset({TELESCOPE})},
        anchor=(MODEL,),
        askable=frozenset({OPTICS}),
    )


def test_an_init_loads_its_links_gates_and_copy() -> None:
    assert LOADED.action_types[ATTACH_CAMERA] == InitAction(
        ATTACH_CAMERA,
        CAMERA,
        links={MOUNTED_ON: ATTACH_GATE},
        derives={OPTICS: Copy(MOUNTED_ON, LENS_KIND)},
    )


def test_a_by_type_loads_in_derives_and_a_copy_link_in_copied_links() -> None:
    # A clone gets its optics by the type of the camera it copies, and is put
    # on that camera's telescope.
    by_type = ByType(COPIED_FROM, {CAMERA: REFLECTOR})
    copy_link = CopyLink(COPIED_FROM, MOUNTED_ON)
    clone = Init(
        CLONE_CAMERA,
        links={COPIED_FROM: {}},
        provenance={
            MODEL: Sampled(),
            OPTICS: by_type,
            MOUNTED_ON: copy_link,
        },
    )
    block = replace(
        CAMERA_BLOCK,
        links={**CAMERA_BLOCK.links, COPIED_FROM: frozenset({CAMERA})},
        inits=(*CAMERA_BLOCK.inits, clone),
    )
    values = BASE_PACK.values
    init_samplers = {
        **values.init_samplers,
        (CLONE_CAMERA, MODEL): values.init_samplers[ATTACH_CAMERA, MODEL],
    }
    pack = worded(
        replace(
            BASE_PACK,
            types=(TELESCOPE_BLOCK, block),
            values=replace(values, init_samplers=init_samplers),
        )
    )

    action = load(pack).action_types[CLONE_CAMERA]

    assert action == InitAction(
        CLONE_CAMERA,
        CAMERA,
        links={COPIED_FROM: {}},
        derives={OPTICS: by_type},
        copied_links={MOUNTED_ON: copy_link},
    )


def test_a_deriving_inits_command_is_accepted_with_the_copied_value() -> None:
    run = LogBuilder(LOADED, id_seed=5).dry_run()
    factory = Factory(seed=5, pack=LOADED)
    install = InitCommand(1, ASTRONOMER.name, INSTALL_TELESCOPE, writes={})
    telescope = _created_id(run.fill_and_decide(install, factory))
    attach = InitCommand(
        2,
        ASTRONOMER.name,
        ATTACH_CAMERA,
        writes={},
        links={MOUNTED_ON: telescope},
    )

    created = _created_id(run.fill_and_decide(attach, factory))
    camera = run.registry.entry(created)

    assert camera is not None
    # The telescope's finder lens is a reflector, so only its lens kind gives
    # a refractor: a copy of the wrong relation would fail here.
    assert true_value(camera, OPTICS) == REFRACTOR


def test_derivation_reads_list_the_copied_relation_on_the_target_type() -> None:
    assert LOADED.derivation_reads == {
        TELESCOPE: frozenset({LENS_KIND}),
        CAMERA: frozenset(),
    }
