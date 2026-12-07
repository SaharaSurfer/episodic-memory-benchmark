from pathlib import Path

from mbench.core.values.samplers import ByValue, Choice
from mbench.packs.declared import (
    Dialogue,
    Fixed,
    Init,
    Move,
    Pack,
    Rel,
    Sampled,
    SpeakerBlock,
    TypeBlock,
    Values,
)
from mbench.packs.spec import (
    Actor,
    Copy,
    Direction,
    Draw,
    Pool,
    Source,
    SourceKind,
    Wording,
)
from tests.packs.base.values import (
    EAST,
    EXTREME,
    GIANT,
    HIGH,
    LARGE,
    LOW,
    NORTH,
    OBSERVING,
    PINHOLE,
    REFLECTOR,
    REFLEX,
    REFRACTOR,
    REPAIRING,
    RETIRED,
    SMALL,
    SOUTH,
    CameraModel,
    Condition,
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
CONDITION = "condition"
INSTALL_TELESCOPE = "INSTALL_TELESCOPE"
REFOCUS_TELESCOPE = "REFOCUS_TELESCOPE"
REPAIR_TELESCOPE = "REPAIR_TELESCOPE"
RETURN_TELESCOPE = "RETURN_TELESCOPE"
RETIRE_TELESCOPE = "RETIRE_TELESCOPE"
CAMERA = "CAMERA"
OPTICS = "optics"
MODEL = "model"
MOUNTED_ON = "mountedOn"
ATTACH_CAMERA = "ATTACH_CAMERA"
MIRROR_SIZES = "mirror_sizes"

# Only a refractor can be refocused, so the MUTATE has a gate to carry.
REFOCUS_GATE = {LENS_KIND: frozenset({REFRACTOR})}
# Only a telescope with a reflector finder is sent away, so one move has
# an extra gate.
REPAIR_GATE = {FINDER_LENS: frozenset({REFLECTOR})}

# A camera goes only on a telescope in use.
ATTACH_GATE = {CONDITION: frozenset({OBSERVING})}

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
        CONDITION: Rel(Condition, askable=True),
    },
    status=CONDITION,
    status_moves=(
        Move(
            REPAIR_TELESCOPE, from_=(OBSERVING,), to=REPAIRING, gate=REPAIR_GATE
        ),
        Move(RETURN_TELESCOPE, from_=(REPAIRING,), to=OBSERVING),
        Move(RETIRE_TELESCOPE, from_=(OBSERVING, REPAIRING), to=RETIRED),
    ),
    inits=(
        Init(
            INSTALL_TELESCOPE,
            entry=OBSERVING,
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

# A camera takes the optics of the telescope it is mounted on, and is
# named by its model.
CAMERA_BLOCK = TypeBlock(
    CAMERA,
    anchor=(MODEL,),
    relations={
        MODEL: Rel(CameraModel),
        OPTICS: Rel(LensKind, askable=True),
    },
    links={MOUNTED_ON: frozenset({TELESCOPE})},
    inits=(
        Init(
            ATTACH_CAMERA,
            links={MOUNTED_ON: ATTACH_GATE},
            provenance={
                MODEL: Sampled(),
                OPTICS: Copy(MOUNTED_ON, LENS_KIND),
            },
        ),
    ),
)

MOUNT_CODES = Choice((NORTH, SOUTH, EAST))
MAGNIFICATIONS = Choice((LOW, HIGH, EXTREME))
# A refractor finder magnifies only a little, so the first magnification
# reads the INIT's fixed finder lens.
FIRST_MAGNIFICATIONS = ByValue(
    FINDER_LENS, {REFLECTOR: MAGNIFICATIONS, REFRACTOR: Choice((LOW,))}
)
CAMERA_MODELS = Choice((PINHOLE, REFLEX))
MIRROR_POOL = Pool(MirrorSize, (SMALL, LARGE, GIANT))

ASTRONOMER = Actor("ASTRONOMER")
OBSERVATORY = Actor("OBSERVATORY")
STARGAZER = SpeakerBlock(
    "stargazer",
    represents=ASTRONOMER.name,
    role="an amateur astronomer who reports only what they observed",
    personas=Path("personas/stargazers.jsonl"),
    draw=Draw.PER_SCENARIO,
    asks=True,
)

# The observatory has no speaker, so its logbook states its acts.
SOURCES = (
    Source(STARGAZER.id, SourceKind.SPEAKER, authority=1),
    Source("logbook", SourceKind.DOCUMENT, authority=2),
)

WORDING = Wording(
    verbs={
        INSTALL_TELESCOPE: "installed {referent}",
        REFOCUS_TELESCOPE: "refocused {referent}",
        REPAIR_TELESCOPE: "sent {referent} for repair",
        RETURN_TELESCOPE: "brought {referent} back from repair",
        RETIRE_TELESCOPE: "retired {referent}",
        ATTACH_CAMERA: "attached {referent}",
    },
    noun_phrases={
        (TELESCOPE, LENS_KIND): "the lens kind of {holder}",
        (TELESCOPE, FINDER_LENS): "the finder lens of {holder}",
        (TELESCOPE, MIRROR_SIZE): "the mirror size of {holder}",
        (TELESCOPE, MAGNIFICATION): "the magnification of {holder}",
        (TELESCOPE, CONDITION): "the condition of {holder}",
        (CAMERA, OPTICS): "the optics of {holder}",
    },
    mentions={
        TELESCOPE: "the {mountCode} telescope",
        CAMERA: "the {model} camera",
    },
    type_nouns={TELESCOPE: "telescope", CAMERA: "camera"},
    init_phrases={
        TELESCOPE: "{referent} was installed",
        CAMERA: "{referent} was attached",
    },
    # Observing is an entry status a move returns to, so it is worded too.
    status_phrases={
        (TELESCOPE, REPAIRING): "{referent} was sent for repair",
        (TELESCOPE, OBSERVING): "{referent} was back in use",
        (TELESCOPE, RETIRED): "{referent} was retired",
    },
    link_phrases={MOUNTED_ON: "sits on"},
    actor_nouns={
        ASTRONOMER.name: "astronomer",
        OBSERVATORY.name: "observatory",
    },
    source_nouns={"logbook": "logbook"},
    render_examples=("900 mm",),
    hops={(MOUNTED_ON, Direction.FORWARD): "the telescope {mention} sits on"},
)

BASE_PACK = Pack(
    types=(TELESCOPE_BLOCK, CAMERA_BLOCK),
    values=Values(
        init_samplers={
            (INSTALL_TELESCOPE, MOUNT_CODE): MOUNT_CODES,
            (INSTALL_TELESCOPE, MIRROR_SIZE): Choice(MIRROR_SIZES),
            (INSTALL_TELESCOPE, MAGNIFICATION): FIRST_MAGNIFICATIONS,
            (ATTACH_CAMERA, MODEL): CAMERA_MODELS,
        },
        step_samplers={(TELESCOPE, MAGNIFICATION): MAGNIFICATIONS},
        pools={MIRROR_SIZES: MIRROR_POOL},
    ),
    dialogue=Dialogue(
        actors=(ASTRONOMER, OBSERVATORY),
        speakers=(STARGAZER,),
        sources=SOURCES,
        owner=ASTRONOMER.name,
        started_by=STARGAZER.id,
        occasion=(
            "The stargazer has come to the observatory to compare notes on"
            " its telescopes and their cameras."
        ),
    ),
    wording=WORDING,
    folder=Path(__file__).parent,
)
