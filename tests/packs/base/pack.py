from mbench.core.values.samplers import Choice
from mbench.packs.declared import (
    Dialogue,
    Fixed,
    Init,
    Pack,
    Rel,
    Sampled,
    SpeakerBlock,
    TypeBlock,
    Values,
)
from mbench.packs.spec import Actor, Pool, Source, SourceKind
from tests.packs.base.values import (
    EAST,
    EXTREME,
    GIANT,
    HIGH,
    LARGE,
    LOW,
    NORTH,
    REFLECTOR,
    REFRACTOR,
    SMALL,
    SOUTH,
    LensKind,
    Magnification,
    MirrorSize,
    MountCode,
)

TELESCOPE = "TELESCOPE"
MOUNT_CODE = "mountCode"
LENS_KIND = "lensKind"
FINDER_LENS = "finderLens"
MIRROR_SIZE = "mirrorSize"
MAGNIFICATION = "magnification"
INSTALL_TELESCOPE = "INSTALL_TELESCOPE"
REFOCUS_TELESCOPE = "REFOCUS_TELESCOPE"
MIRROR_SIZES = "mirror_sizes"

# Only a refractor can be refocused, so the MUTATE has a gate to carry.
REFOCUS_GATE = {LENS_KIND: frozenset({REFRACTOR})}

TELESCOPE_BLOCK = TypeBlock(
    TELESCOPE,
    nameable=True,
    anchor=(MOUNT_CODE,),
    relations={
        MOUNT_CODE: Rel(MountCode),
        LENS_KIND: Rel(LensKind),
        FINDER_LENS: Rel(LensKind),
        MIRROR_SIZE: Rel(MirrorSize, askable=True),
        MAGNIFICATION: Rel(
            Magnification,
            askable=True,
            extended_by=REFOCUS_TELESCOPE,
            gate=REFOCUS_GATE,
        ),
    },
    inits=(
        Init(
            INSTALL_TELESCOPE,
            provenance={
                MOUNT_CODE: Sampled(),
                LENS_KIND: Fixed(REFRACTOR),
                FINDER_LENS: Fixed(REFLECTOR),
                MIRROR_SIZE: Sampled(),
                MAGNIFICATION: Sampled(),
            },
        ),
    ),
)

MOUNT_CODES = Choice((NORTH, SOUTH, EAST))
MAGNIFICATIONS = Choice((LOW, HIGH, EXTREME))
MIRROR_POOL = Pool(MirrorSize, (SMALL, LARGE, GIANT))

ASTRONOMER = Actor("ASTRONOMER")
OBSERVATORY = Actor("OBSERVATORY")
STARGAZER = SpeakerBlock("stargazer", represents=ASTRONOMER.name)

# The observatory has no speaker, so its logbook states its acts.
SOURCES = (
    Source(STARGAZER.id, SourceKind.SPEAKER, authority=1),
    Source("logbook", SourceKind.DOCUMENT, authority=2),
)

BASE_PACK = Pack(
    types=(TELESCOPE_BLOCK,),
    values=Values(
        init_samplers={
            (INSTALL_TELESCOPE, MOUNT_CODE): MOUNT_CODES,
            (INSTALL_TELESCOPE, MIRROR_SIZE): Choice(MIRROR_SIZES),
            (INSTALL_TELESCOPE, MAGNIFICATION): MAGNIFICATIONS,
        },
        step_samplers={(TELESCOPE, MAGNIFICATION): MAGNIFICATIONS},
        pools={MIRROR_SIZES: MIRROR_POOL},
    ),
    dialogue=Dialogue(
        actors=(ASTRONOMER, OBSERVATORY),
        speakers=(STARGAZER,),
        sources=SOURCES,
        owner=ASTRONOMER.name,
    ),
)
