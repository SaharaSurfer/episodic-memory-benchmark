from dataclasses import replace
from decimal import Decimal

from mbench.core.values.day_offset import DayOffset
from mbench.core.values.samplers import Choice
from mbench.packs.declared import (
    DROP,
    FORCE,
    Alt,
    Each,
    EtaBounds,
    Existing,
    InitStep,
    Intent,
    MutateStep,
    Pack,
    Rel,
    live,
    one_of,
)
from mbench.packs.spec import Then
from tests.packs.base.behaviour import (
    CAMERA_ROLE,
    INSTALL_STEP,
    LOGBOOK,
    REPAIR_STEP,
    RETIRE,
    RETURN_STEP,
    SCOPE,
)
from tests.packs.base.pack import (
    ASTRONOMER,
    ATTACH_CAMERA,
    INSTALL_TELESCOPE,
    MOUNTED_ON,
    OBSERVATORY,
    REFOCUS_TELESCOPE,
    RETURN_TELESCOPE,
    TELESCOPE,
)
from tests.packs.base.samplers import drawing_a_camera_relation

# `Each` roles

SCOPES = "scopes"

# The astronomer refocuses each telescope the role binds.
REFOCUS_EACH = MutateStep(
    REFOCUS_TELESCOPE, referent=SCOPES, initiator=ASTRONOMER.name
)

# The astronomer refocuses every telescope in use, then installs another.
SERVICE_ALL = Intent(
    "service_all",
    roles={SCOPES: Each(TELESCOPE, where=live)},
    steps=(
        REFOCUS_EACH,
        InitStep(
            INSTALL_TELESCOPE, creates="new_scope", initiator=ASTRONOMER.name
        ),
    ),
)

# Live caps

OTHER_SCOPE = "other_scope"

# The astronomer sets up two telescopes at once.
INSTALL_TWO = Intent(
    "install_two",
    roles={},
    steps=(
        InitStep(INSTALL_TELESCOPE, creates=SCOPE, initiator=ASTRONOMER.name),
        InitStep(
            INSTALL_TELESCOPE, creates=OTHER_SCOPE, initiator=ASTRONOMER.name
        ),
    ),
)

# Arcs

# The telescope must come back exactly two sessions on, so its return is
# forced in its window's one session and never offered as due.
REPAIR_AND_RETURN_IN_TWO = Intent(
    "repair_and_return_in_two",
    roles={SCOPE: Existing(TELESCOPE)},
    steps=(REPAIR_STEP, replace(RETURN_STEP, after=(2, 2))),
)

# Dates

ATTACHED_ON = "attachedOn"


def install_then_refocus(
    name: str, after: tuple[int, int], then: Then, eta: EtaBounds
) -> Intent:
    """An arc installing a telescope, then refocusing it inside the window."""

    refocus = MutateStep(
        REFOCUS_TELESCOPE,
        referent=SCOPE,
        initiator=ASTRONOMER.name,
        after=after,
        then=then,
        eta=eta,
    )

    return Intent(name, roles={}, steps=(INSTALL_STEP, refocus))


# Its refocus is forced the next session, at least five days on.
REFOCUS_LATE = install_then_refocus("refocus_late", (1, 1), FORCE, (5, None))
# Its refocus is forced the next session, at most three days on: it can't
# share that gap with a refocus reserved five days on.
REFOCUS_SOON = install_then_refocus("refocus_soon", (1, 1), FORCE, (None, 3))
# Its refocus is forced two sessions on, at most three days on.
REFOCUS_IN_TWO = install_then_refocus(
    "refocus_in_two", (2, 2), FORCE, (None, 3)
)

# The next session, at most two days on, the observatory either mounts a
# camera on the new telescope or retires it.
INSTALL_THEN_DECIDE = Intent(
    "install_then_decide",
    roles={},
    steps=(
        INSTALL_STEP,
        one_of(
            (
                Alt(
                    (
                        InitStep(
                            ATTACH_CAMERA,
                            creates=CAMERA_ROLE,
                            links={MOUNTED_ON: SCOPE},
                            initiator=OBSERVATORY.name,
                            source=LOGBOOK,
                        ),
                    ),
                    weight=4,
                ),
                RETIRE,
            ),
            after=(1, 1),
            then=FORCE,
            eta=(None, 2),
        ),
    ),
)

# Some session of the next three, four days on at the least, the
# observatory either brings the new telescope back, which it can't, as it
# was never sent away, or retires it.
RETURN_OR_RETIRE_AFTER_FOUR_DAYS = Intent(
    "return_or_retire_after_four_days",
    roles={},
    steps=(
        INSTALL_STEP,
        one_of(
            (
                Alt(
                    (
                        MutateStep(
                            RETURN_TELESCOPE,
                            referent=SCOPE,
                            initiator=OBSERVATORY.name,
                            source=LOGBOOK,
                        ),
                    )
                ),
                RETIRE,
            ),
            after=(1, 3),
            then=DROP,
            eta=(4, None),
        ),
    ),
)


def cameras_attached(days_back: int) -> Pack:
    """The synthetic pack, each camera dated this many days back."""

    days = Choice((DayOffset(Decimal(-days_back)),))

    return drawing_a_camera_relation(ATTACHED_ON, Rel(DayOffset), days)


# A camera dated three days back can't go on a telescope installed in its
# session, nor in one at most two days before.
CAMERAS_THREE_DAYS_BACK = cameras_attached(3)
