from dataclasses import replace

from mbench.packs.declared import Behaviour, EventStep, Existing, Intent, Pack
from tests.packs.base.pack import (
    ASTRONOMER,
    ATTACH_CAMERA,
    BASE_PACK,
    INSTALL_TELESCOPE,
    MOUNTED_ON,
    OBSERVATORY,
    REPAIR_TELESCOPE,
    RETURN_TELESCOPE,
    TELESCOPE,
)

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

# A status move by the observatory, stated by its logbook in writing.
RETURN_FROM_REPAIR = Intent(
    "return_from_repair",
    roles={SCOPE: Existing(TELESCOPE)},
    steps=(
        EventStep(
            RETURN_TELESCOPE,
            referent=SCOPE,
            initiator=OBSERVATORY.name,
            source=LOGBOOK,
        ),
    ),
)

# An INIT whose new camera links to an existing telescope.
ATTACH = Intent(
    "attach_camera",
    roles={SCOPE: Existing(TELESCOPE)},
    steps=(
        EventStep(
            ATTACH_CAMERA,
            creates=CAMERA_ROLE,
            links={MOUNTED_ON: SCOPE},
            initiator=ASTRONOMER.name,
        ),
    ),
)

BEHAVIOUR = Behaviour(
    intents=(INSTALL, SEND_FOR_REPAIR, RETURN_FROM_REPAIR, ATTACH)
)

SYNTHETIC_PACK = replace(BASE_PACK, behaviour=BEHAVIOUR)


def with_intents(*intents: Intent) -> Pack:
    """The synthetic pack with these intents in place of its own."""

    return replace(SYNTHETIC_PACK, behaviour=Behaviour(intents=intents))
