from collections.abc import Mapping
from dataclasses import replace

from mbench.core.recipes import RecipeName
from mbench.packs.declared import (
    ANY,
    DROP,
    FORCE,
    Alt,
    Behaviour,
    Created,
    DisclosureStep,
    Existing,
    IdleRangeBounds,
    InitStep,
    Intent,
    LiveCapBounds,
    MutateStep,
    Pack,
    live,
    no_live_linked,
    one_of,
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
    RETIRE_TELESCOPE,
    RETURN_TELESCOPE,
    TELESCOPE,
)
from tests.packs.base.values import REPAIRING

LOGBOOK = "logbook"
SCOPE = "scope"
CAMERA_ROLE = "camera"

# The astronomer sets up a new telescope, bound to the scope role.
INSTALL_STEP = InitStep(
    INSTALL_TELESCOPE, creates=SCOPE, initiator=ASTRONOMER.name
)

# An INIT on its own.
INSTALL = Intent("install_telescope", roles={}, steps=(INSTALL_STEP,))

# A status move on an existing telescope.
SEND_FOR_REPAIR = Intent(
    "send_for_repair",
    roles={SCOPE: Existing(TELESCOPE)},
    steps=(
        MutateStep(REPAIR_TELESCOPE, referent=SCOPE, initiator=ASTRONOMER.name),
    ),
)

# A status move by the observatory, stated by its logbook in writing, on a
# telescope away for repair.
RETURN_FROM_REPAIR = Intent(
    "return_from_repair",
    roles={SCOPE: Existing(TELESCOPE, where=value(CONDITION, REPAIRING))},
    steps=(
        MutateStep(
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
        InitStep(
            ATTACH_CAMERA,
            creates=CAMERA_ROLE,
            links={MOUNTED_ON: SCOPE},
            initiator=ASTRONOMER.name,
        ),
    ),
)

REPAIR_STEP = MutateStep(
    REPAIR_TELESCOPE, referent=SCOPE, initiator=ASTRONOMER.name
)
# The observatory must bring the telescope back within a few sessions, and
# within ten days.
RETURN_STEP = MutateStep(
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
        INSTALL_STEP,
        MutateStep(
            REFOCUS_TELESCOPE,
            referent=SCOPE,
            initiator=ASTRONOMER.name,
            after=(1, 2),
            then=DROP,
            eta=(2, None),
        ),
    ),
)

RETURN_AND_ATTACH = Alt(
    (
        MutateStep(
            RETURN_TELESCOPE,
            referent=SCOPE,
            initiator=OBSERVATORY.name,
            source=LOGBOOK,
        ),
        InitStep(
            ATTACH_CAMERA,
            creates=CAMERA_ROLE,
            links={MOUNTED_ON: SCOPE},
            initiator=OBSERVATORY.name,
            source=LOGBOOK,
        ),
    ),
    weight=4,
)
RETIRE = Alt(
    (
        MutateStep(
            RETIRE_TELESCOPE,
            referent=SCOPE,
            initiator=OBSERVATORY.name,
            source=LOGBOOK,
        ),
    ),
)
DECISION_STEP = one_of(
    (RETURN_AND_ATTACH, RETIRE), after=(1, 3), then=FORCE, eta=(1, 10)
)

# A decision arc: within a few sessions of the repair the observatory either
# brings the telescope back with a camera on it, or retires it.
REPAIR_OR_RETIRE = Intent(
    "repair_or_retire",
    roles={SCOPE: Existing(TELESCOPE)},
    steps=(REPAIR_STEP, DECISION_STEP),
)

# An arc whose later INIT links to the entity its first step created: the
# observatory must mount a camera on the new telescope, if it is still live.
INSTALL_AND_ATTACH = Intent(
    "install_and_attach",
    roles={SCOPE: Created(where=live)},
    steps=(
        INSTALL_STEP,
        InitStep(
            ATTACH_CAMERA,
            creates=CAMERA_ROLE,
            links={MOUNTED_ON: SCOPE},
            initiator=OBSERVATORY.name,
            source=LOGBOOK,
            after=(1, 2),
            then=FORCE,
            eta=(1, 7),
        ),
    ),
)

# An arc refocusing a telescope after mounting a new camera on it: a
# refocus injected alone would come with no camera, so no MUTATE recipe may
# mirror it.
ATTACH_AND_REFOCUS = Intent(
    "attach_and_refocus",
    roles={
        SCOPE: Existing(
            TELESCOPE, where=live & no_live_linked(CAMERA, MOUNTED_ON)
        )
    },
    steps=(
        InitStep(
            ATTACH_CAMERA,
            creates=CAMERA_ROLE,
            links={MOUNTED_ON: SCOPE},
            initiator=ASTRONOMER.name,
        ),
        MutateStep(
            REFOCUS_TELESCOPE,
            referent=SCOPE,
            initiator=ASTRONOMER.name,
            after=(1, 2),
            then=DROP,
            eta=(2, None),
        ),
    ),
)

# Distinct, so each weight shows it lands on its own entry.
DECOY_WEIGHTS: Mapping[str, float] = {
    RecipeName.TOP_UP: 1,
    RecipeName.LURE: 2,
    RecipeName.LURE_FRESH_HOLDER: 3,
    RecipeName.LURE_UPDATE: 4,
    INSTALL_TELESCOPE: 5,
    ATTACH_CAMERA: 6,
}
# The share of double-disclosure decoys drawn as conflicts, the rest agreeing.
CONFLICT_WEIGHT = 0.5

BEHAVIOUR = Behaviour(
    intents=(
        INSTALL,
        SEND_FOR_REPAIR,
        RETURN_FROM_REPAIR,
        ATTACH,
        REPAIR_AND_RETURN,
        INSTALL_AND_REFOCUS,
        REPAIR_OR_RETIRE,
        INSTALL_AND_ATTACH,
    ),
    # A camera is left uncapped, to load as a type with no cap.
    live_caps={TELESCOPE: (1, 3), CAMERA: None},
    # Above a day, so a gap the date bounds squeeze to one shows.
    idle_range=(2, 6),
    decoy_weights=DECOY_WEIGHTS,
    conflict_weight=CONFLICT_WEIGHT,
)

SYNTHETIC_PACK = replace(BASE_PACK, behaviour=BEHAVIOUR)


def with_intents(*intents: Intent, base: Pack = BASE_PACK) -> Pack:
    """The synthetic behaviour on `base`, these intents replacing namesakes."""

    # Its other intents stay, so every ActionType is still used.
    names = {intent.name for intent in intents}
    kept = tuple(
        intent for intent in BEHAVIOUR.intents if intent.name not in names
    )

    return replace(base, behaviour=replace(BEHAVIOUR, intents=kept + intents))


def refocused_after_attaching(*extra: Intent) -> Pack:
    """The synthetic pack refocusing only after a new camera, plus `extra`."""

    # Each intent keeps its place, so the others draw as before.
    intents = (
        tuple(
            ATTACH_AND_REFOCUS if intent is INSTALL_AND_REFOCUS else intent
            for intent in BEHAVIOUR.intents
        )
        + extra
    )

    return replace(
        SYNTHETIC_PACK, behaviour=replace(BEHAVIOUR, intents=intents)
    )


def without_intent(name: str) -> Pack:
    """The synthetic pack with its intent of this name left out."""

    kept = tuple(intent for intent in BEHAVIOUR.intents if intent.name != name)

    return replace(SYNTHETIC_PACK, behaviour=replace(BEHAVIOUR, intents=kept))


def with_live_cap(
    entity_type: str,
    bounds: LiveCapBounds | None,
    base: Pack = SYNTHETIC_PACK,
) -> Pack:
    """`base`, the synthetic pack by default, with this type's range set."""

    assert base.behaviour is not None
    live_caps = {**base.behaviour.live_caps, entity_type: bounds}

    return replace(base, behaviour=replace(base.behaviour, live_caps=live_caps))


def with_idle_range(bounds: IdleRangeBounds) -> Pack:
    """The synthetic pack with this idle range."""

    return replace(
        SYNTHETIC_PACK, behaviour=replace(BEHAVIOUR, idle_range=bounds)
    )


def with_decoy_weights(
    weights: Mapping[str, float] | None, base: Pack = SYNTHETIC_PACK
) -> Pack:
    """`base`, the synthetic pack by default, with these decoy weights."""

    assert base.behaviour is not None

    return replace(
        base, behaviour=replace(base.behaviour, decoy_weights=weights)
    )


def with_conflict_weight(
    weight: float | None, base: Pack = SYNTHETIC_PACK
) -> Pack:
    """`base`, the synthetic pack by default, with this conflict weight."""

    assert base.behaviour is not None

    return replace(
        base, behaviour=replace(base.behaviour, conflict_weight=weight)
    )


def unweighted(pack: Pack) -> Pack:
    """`pack` with no decoy weights, for a fixture reshaping its recipes."""

    # A weight naming a recipe the fixture's intents no longer enable would
    # be refused, and such a fixture tests something other than decoys.
    return with_decoy_weights(None, base=pack)


def one_camera(base: Pack) -> Pack:
    """`base` with one camera live at most, and telescopes uncapped."""

    return with_live_cap(
        TELESCOPE, None, base=with_live_cap(CAMERA, (1, 1), base=base)
    )


def ungated_cameras(base: Pack) -> Pack:
    """`base` with a camera's link to its telescope left ungated."""

    # As a finance card's link to its account: only a role filter can
    # refuse the endpoint, so a camera may go on a retired telescope.
    camera = next(block for block in base.types if block.name == CAMERA)
    (attach,) = camera.inits
    ungated = replace(attach, links={MOUNTED_ON: {}})
    types = tuple(
        replace(block, inits=(ungated,)) if block is camera else block
        for block in base.types
    )

    return replace(base, types=types)


def without_live_cap(entity_type: str) -> Pack:
    """The synthetic pack with the type left out of its live caps."""

    live_caps = {
        name: bounds
        for name, bounds in BEHAVIOUR.live_caps.items()
        if name != entity_type
    }

    return replace(
        SYNTHETIC_PACK, behaviour=replace(BEHAVIOUR, live_caps=live_caps)
    )


# Intents outside the behaviour, for tests to add with `with_intents`.

# The observatory retires a telescope still in use.
RETIRE_LIVE = Intent(
    "retire_live",
    roles={SCOPE: Existing(TELESCOPE, where=live)},
    steps=(
        MutateStep(
            RETIRE_TELESCOPE,
            referent=SCOPE,
            initiator=OBSERVATORY.name,
            source=LOGBOOK,
        ),
    ),
)

SUBJECT = "subject"
# The observatory asks its logbook all it holds on any live entity.
ASK_ABOUT = Intent(
    "ask_about",
    roles={SUBJECT: Existing(ANY, where=live)},
    steps=(
        DisclosureStep(SUBJECT, initiator=OBSERVATORY.name, source=LOGBOOK),
    ),
)
