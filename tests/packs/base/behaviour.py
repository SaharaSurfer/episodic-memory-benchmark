from dataclasses import replace

from mbench.packs.declared import (
    DROP,
    FORCE,
    Behaviour,
    EventStep,
    Existing,
    Intent,
    Pack,
    live,
    no_live_linked,
    value,
)
from tests.packs.base.pack import (
    ASTRONOMER,
    ATTACH_CAMERA,
    BASE_PACK,
    CAMERA,
    CONDITION,
    INSTALL_TELESCOPE,
    MOUNTED_ON,
    OBSERVATORY,
    REFOCUS_TELESCOPE,
    REPAIR_TELESCOPE,
    RETURN_TELESCOPE,
    TELESCOPE,
)
from tests.packs.base.values import REPAIRING

LOGBOOK = "logbook"
SCOPE = "scope"
CAMERA_ROLE = "camera"

# An INIT on its own: the astronomer sets up a new telescope.
INSTALL = Intent(
    "install_telescope",
    roles={},
    steps=(
        EventStep(INSTALL_TELESCOPE, creates=SCOPE, initiator=ASTRONOMER.name),
    ),
)

# A status move on an existing telescope.
SEND_FOR_REPAIR = Intent(
    "send_for_repair",
    roles={SCOPE: Existing(TELESCOPE)},
    steps=(
        EventStep(REPAIR_TELESCOPE, referent=SCOPE, initiator=ASTRONOMER.name),
    ),
)

# A status move by the observatory, stated by its logbook in writing, on a
# telescope away for repair.
RETURN_FROM_REPAIR = Intent(
    "return_from_repair",
    roles={SCOPE: Existing(TELESCOPE, where=value(CONDITION, REPAIRING))},
    steps=(
        EventStep(
            RETURN_TELESCOPE,
            referent=SCOPE,
            initiator=OBSERVATORY.name,
            source=LOGBOOK,
        ),
    ),
)

# An INIT whose new camera links to an existing telescope in use that has
# no camera yet.
ATTACH = Intent(
    "attach_camera",
    roles={
        SCOPE: Existing(
            TELESCOPE, where=live & no_live_linked(CAMERA, MOUNTED_ON)
        )
    },
    steps=(
        EventStep(
            ATTACH_CAMERA,
            creates=CAMERA_ROLE,
            links={MOUNTED_ON: SCOPE},
            initiator=ASTRONOMER.name,
        ),
    ),
)

REPAIR_STEP = EventStep(
    REPAIR_TELESCOPE, referent=SCOPE, initiator=ASTRONOMER.name
)
# The observatory must bring the telescope back within a few sessions, and
# within ten days.
RETURN_STEP = EventStep(
    RETURN_TELESCOPE,
    referent=SCOPE,
    initiator=OBSERVATORY.name,
    source=LOGBOOK,
    after=(1, 3),
    then=FORCE,
    eta=(1, 10),
)

# An arc with an obligation.
REPAIR_AND_RETURN = Intent(
    "repair_and_return",
    roles={SCOPE: Existing(TELESCOPE)},
    steps=(REPAIR_STEP, RETURN_STEP),
)

# An arc with an option: the astronomer may refocus the new telescope some
# sessions later, or never.
INSTALL_AND_REFOCUS = Intent(
    "install_and_refocus",
    roles={},
    steps=(
        EventStep(INSTALL_TELESCOPE, creates=SCOPE, initiator=ASTRONOMER.name),
        EventStep(
            REFOCUS_TELESCOPE,
            referent=SCOPE,
            initiator=ASTRONOMER.name,
            after=(1, 2),
            then=DROP,
            eta=(2, None),
        ),
    ),
)

BEHAVIOUR = Behaviour(
    intents=(
        INSTALL,
        SEND_FOR_REPAIR,
        RETURN_FROM_REPAIR,
        ATTACH,
        REPAIR_AND_RETURN,
        INSTALL_AND_REFOCUS,
    )
)

SYNTHETIC_PACK = replace(BASE_PACK, behaviour=BEHAVIOUR)


def with_intents(*intents: Intent) -> Pack:
    """The synthetic pack with these intents in place of its own."""

    return replace(SYNTHETIC_PACK, behaviour=Behaviour(intents=intents))
