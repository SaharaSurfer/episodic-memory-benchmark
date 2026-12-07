from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from decimal import Decimal

from mbench.core.log_builder import LogBuilder
from mbench.core.recipes import RecipeName
from mbench.core.records.commands import InitCommand, MutateCommand, ReadCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import AcceptedCommand, InitEvent, IntentStep, Log
from mbench.core.values.day_offset import DayOffset
from mbench.core.values.protocol import ValueClass
from mbench.core.values.samplers import Choice, Range, Step
from mbench.packs.declared import (
    DROP,
    FORCE,
    Alt,
    Created,
    DisclosureStep,
    Existing,
    Fixed,
    InitStep,
    Intent,
    Move,
    MutateStep,
    Pack,
    Rel,
    Sampled,
    TypeBlock,
    Where,
    live,
    no_live_linked,
    one_of,
    value,
)
from mbench.packs.loader import load
from mbench.packs.spec import (
    Copy,
    InitAction,
    LoadedPack,
    RecipeBinding,
    Source,
    SourceKind,
)
from tests.packs.base.behaviour import (
    ATTACH,
    CAMERA_ROLE,
    INSTALL,
    INSTALL_AND_ATTACH,
    INSTALL_AND_REFOCUS,
    INSTALL_STEP,
    LOGBOOK,
    RETIRE_LIVE,
    SCOPE,
    SYNTHETIC_PACK,
    refocused_after_attaching,
    unweighted,
    with_conflict_weight,
    with_decoy_weights,
    with_intents,
)
from tests.packs.base.pack import (
    ASTRONOMER,
    ATTACH_CAMERA,
    BASE_PACK,
    CAMERA,
    CONDITION,
    FINDER_LENS,
    INSTALL_TELESCOPE,
    MAGNIFICATION,
    MIRROR_SIZE,
    MODEL,
    MOUNT_CODE,
    MOUNTED_ON,
    OBSERVATORY,
    OPTICS,
    REFOCUS_TELESCOPE,
    REPAIR_TELESCOPE,
    RETIRE_TELESCOPE,
    RETURN_TELESCOPE,
    TELESCOPE,
)
from tests.packs.base.samplers import (
    FOCAL_LENGTH,
    FOCAL_LENGTHS,
    INSTALL_DAYS,
    INSTALLED_ON,
    REFIT_TELESCOPE,
    REFOCUS,
    drawing_a_telescope_relation,
    with_init_sampler,
    with_step_sampler,
)
from tests.packs.base.shapes import (
    CAMERA_LURE,
    CAMERA_ON_FAR_CAMERA,
    CAMERA_ON_FAR_TELESCOPE,
    CAMERA_ON_FRESH_CAMERA,
    CAMERA_ON_FRESH_TELESCOPE,
    CAMERA_WITH_FRESH_CAMERA,
    TELESCOPE_LURE,
    TELESCOPE_WITH_FRESH_CAMERA,
    load_disabling,
)
from tests.packs.base.values import (
    A1,
    A2,
    C9,
    EAST,
    EXTREME,
    HIGH,
    LOW,
    NAMED_PINHOLE,
    NAMED_REFLEX,
    NORTH,
    OBSERVING,
    P1,
    P2,
    PINHOLE,
    R1,
    REFRACTOR,
    RETIRED,
    SERIALS,
    SMALL,
    SOUTH,
    THIRD_PINHOLE,
    THIRD_RANGEFINDER,
    THIRD_REFLEX,
    Z9,
    CameraModel,
    Condition,
    FarMountCode,
    FocalLength,
    Magnification,
    MountCode,
    NearCameraModel,
    NearMountCode,
    ScopedWideMountCode,
    Serial,
    ThirdCameraModel,
    WideMountCode,
)
from tests.packs.base.wording import worded

# The synthetic pack with no decoy weights, so its empty mix leaves every
# slot a cell doesn't need empty: what a test of one rule builds holds only
# what the cell needs. Each pack below derives from it.
PLAIN_PACK = unweighted(SYNTHETIC_PACK)
PACK = load(PLAIN_PACK)
# The synthetic pack with its decoy weights, for tests of decoys.
DECOY_PACK = load(SYNTHETIC_PACK)

# A role for a telescope an arc binds besides the one it installs.
OTHER_SCOPE = "other_scope"


def plain_intents(*intents: Intent, base: Pack = BASE_PACK) -> Pack:
    """As `with_intents`, with no decoy weights, as every pack here."""

    return unweighted(with_intents(*intents, base=base))


def condition_unasked(pack: Pack = PLAIN_PACK) -> LoadedPack:
    """The pack, loaded, with no question asking a telescope's condition."""

    return load(_unasked(pack, CONDITION))


def _telescope_changed(
    pack: Pack, change: Callable[[TypeBlock], TypeBlock]
) -> Pack:
    """The pack with its telescope block changed."""

    return replace(
        pack,
        types=tuple(
            change(block) if block.name == TELESCOPE else block
            for block in pack.types
        ),
    )


def _unasked(pack: Pack, *relations: str) -> Pack:
    """The pack with no question asking these relations of a telescope."""

    def unasking(block: TypeBlock) -> TypeBlock:
        unasked = {
            relation: replace(block.relations[relation], askable=False)
            for relation in relations
        }

        return replace(block, relations={**block.relations, **unasked})

    return _telescope_changed(pack, unasking)


# Logs written with `PACK` hold under it too. A telescope's magnification is
# then the only asked pair a top-up can write, as its mirror size has no
# MUTATE, so a cell met with no injection has no other way to be built.
CONDITION_UNASKED = condition_unasked()

# The astronomer refits a telescope to another focal length.
REFIT = Intent(
    "refit_telescope",
    roles={SCOPE: Existing(TELESCOPE)},
    steps=(
        MutateStep(REFIT_TELESCOPE, referent=SCOPE, initiator=ASTRONOMER.name),
    ),
)


def _with_focal_length() -> Pack:
    """The synthetic pack whose telescope also holds an asked focal length."""

    first = drawing_a_telescope_relation(
        FOCAL_LENGTH,
        Rel(FocalLength, askable=True, extended_by=REFIT_TELESCOPE),
        Choice((FOCAL_LENGTHS.at(0),)),
    )
    stepped = with_step_sampler(TELESCOPE, FOCAL_LENGTH, REFOCUS, pack=first)

    return plain_intents(REFIT, base=stepped)


# A focal length starts at 600 mm and steps by 100 mm up to 900 mm: four
# values a pair can hold in turn, where every other asked relation of the
# synthetic pack holds three at most. Write it with `focal_length_writer`.
FOCAL_LENGTH_PACK = load(_with_focal_length())

SERIAL = "serial"
RENUMBER_TELESCOPE = "RENUMBER_TELESCOPE"

# The astronomer has a telescope engraved with a new serial number.
RENUMBER = Intent(
    "renumber_telescope",
    roles={SCOPE: Existing(TELESCOPE)},
    steps=(
        MutateStep(
            RENUMBER_TELESCOPE, referent=SCOPE, initiator=ASTRONOMER.name
        ),
    ),
)


def _with_serial() -> Pack:
    """The synthetic pack whose telescope also holds an asked serial."""

    every_serial = Choice(SERIALS)
    first = drawing_a_telescope_relation(
        SERIAL,
        Rel(Serial, askable=True, extended_by=RENUMBER_TELESCOPE),
        every_serial,
    )
    stepped = with_step_sampler(TELESCOPE, SERIAL, every_serial, pack=first)

    return _unasked(
        plain_intents(RENUMBER, base=stepped),
        MAGNIFICATION,
        CONDITION,
    )


# A telescope's serial is a scoped identifier, one of five, and the only
# asked pair a top-up can write. Write it with `Writer(SERIAL_PACK)`, naming
# each install's serial.
SERIAL_PACK = load(_with_serial())


NOTICE = "notice"


def _contestable(
    pack: Pack, action: str, initiator: str = OBSERVATORY.name
) -> Pack:
    """The pack where the initiator, the observatory unless named, also takes
    the action, as the logbook says, and a notice speaks with the logbook's
    authority.

    The owner states none of the logbook's entries, so a value the action
    writes may be contested, by the logbook twice or with the notice.
    """

    behaviour = pack.behaviour
    assert behaviour is not None, "the pack has no intents"
    intent = Intent(
        f"{initiator.lower()}_{action.lower()}",
        roles={SCOPE: Existing(TELESCOPE)},
        steps=(
            MutateStep(
                action,
                referent=SCOPE,
                initiator=initiator,
                source=LOGBOOK,
            ),
        ),
    )
    notice = Source(NOTICE, SourceKind.DOCUMENT, authority=2)
    source_nouns = {**pack.wording.source_nouns, NOTICE: NOTICE}

    return replace(
        pack,
        behaviour=replace(behaviour, intents=(*behaviour.intents, intent)),
        dialogue=replace(
            pack.dialogue, sources=(*pack.dialogue.sources, notice)
        ),
        wording=replace(pack.wording, source_nouns=source_nouns),
    )


def asking_only(pack: Pack, relation: str) -> Pack:
    """The pack with no question asking any other relation of a telescope."""

    (telescope,) = (block for block in pack.types if block.name == TELESCOPE)
    others = [
        other
        for other, rel in telescope.relations.items()
        if rel.askable and other != relation
    ]

    return _unasked(pack, *others)


def _with_noun_phrase(
    pack: Pack, entity_type: str, relation: str, phrase: str
) -> Pack:
    """The pack whose wording also states this relation by this phrase."""

    noun_phrases = {
        **pack.wording.noun_phrases,
        (entity_type, relation): phrase,
    }

    return replace(
        pack, wording=replace(pack.wording, noun_phrases=noun_phrases)
    )


def _camera_changed(
    pack: Pack, change: Callable[[TypeBlock], TypeBlock]
) -> Pack:
    """The pack with its camera block changed."""

    return replace(
        pack,
        types=tuple(
            change(block) if block.name == CAMERA else block
            for block in pack.types
        ),
    )


def _cameras_named(
    pack: Pack,
    models: tuple[CameraModel, ...] = (NAMED_PINHOLE, NAMED_REFLEX),
) -> Pack:
    """The pack whose cameras a question names, asking none of their own.

    So a question at hops 1 names a camera and asks of its telescope. Its
    cameras take one of the models, all of one zoned class.
    """

    def named(block: TypeBlock) -> TypeBlock:
        model = replace(block.relations[MODEL], cls=type(models[0]))
        optics = replace(block.relations[OPTICS], askable=False)

        return replace(
            block,
            nameable=True,
            relations={**block.relations, MODEL: model, OPTICS: optics},
        )

    return with_init_sampler(
        ATTACH_CAMERA,
        MODEL,
        Choice(models),
        _camera_changed(pack, named),
    )


def _camera_models_asked(pack: Pack) -> Pack:
    """The pack where a question may ask a camera's model."""

    def asked(block: TypeBlock) -> TypeBlock:
        model = replace(block.relations[MODEL], askable=True)

        return replace(block, relations={**block.relations, MODEL: model})

    return _with_noun_phrase(
        _camera_changed(pack, asked), CAMERA, MODEL, "the model of {holder}"
    )


# A question may name a camera, by a model none looks like, and asks only
# a telescope's relations. Write it with `Writer(NAMED_CAMERA_PACK)`, naming
# each camera's model.
NAMED_CAMERA_PACK = load(_cameras_named(PLAIN_PACK))
# As `NAMED_CAMERA_PACK`, asking only a telescope's condition.
NAMED_CAMERA_CONDITION_ASKED = load(
    asking_only(_cameras_named(PLAIN_PACK), CONDITION)
)
# As `NAMED_CAMERA_PACK`, asking only a telescope's magnification.
NAMED_CAMERA_MAGNIFICATION_ASKED = load(
    asking_only(_cameras_named(PLAIN_PACK), MAGNIFICATION)
)


def _cameras_stated(pack: Pack) -> Pack:
    """The pack whose camera holds an asked condition, observing from attach."""

    def stated(block: TypeBlock) -> TypeBlock:
        (attach,) = block.inits
        condition = Rel(Condition, askable=True)

        return replace(
            block,
            relations={**block.relations, CONDITION: condition},
            status=CONDITION,
            inits=(replace(attach, entry=OBSERVING),),
        )

    return _with_noun_phrase(
        _camera_changed(pack, stated),
        CAMERA,
        CONDITION,
        "the condition of {holder}",
    )


# A camera has a condition a question may ask, so an attach's filter, which
# reads whether a live camera is on the telescope, reads the camera's.
STATED_CAMERA_PACK = load(_cameras_stated(PLAIN_PACK))


# The model a telescope is fitted for, which a camera mounted on it copies.
FITTED_MODEL = "fittedModel"


def _camera_models_copied(pack: Pack) -> Pack:
    """The pack whose cameras copy their model, their anchor, from the scope."""

    models = pack.values.init_samplers[ATTACH_CAMERA, MODEL]

    def fitted(block: TypeBlock) -> TypeBlock:
        (install,) = block.inits
        provenance = {**install.provenance, FITTED_MODEL: Sampled()}
        rel = Rel(NearCameraModel)

        return replace(
            block,
            relations={**block.relations, FITTED_MODEL: rel},
            inits=(replace(install, provenance=provenance),),
        )

    def copied(block: TypeBlock) -> TypeBlock:
        (attach,) = block.inits
        model = Copy(MOUNTED_ON, FITTED_MODEL)
        provenance = {**attach.provenance, MODEL: model}

        return replace(block, inits=(replace(attach, provenance=provenance),))

    # Drawn for the telescope now, and never for the camera.
    init_samplers = {
        **{
            key: sampler
            for key, sampler in pack.values.init_samplers.items()
            if key != (ATTACH_CAMERA, MODEL)
        },
        (INSTALL_TELESCOPE, FITTED_MODEL): models,
    }

    changed = replace(
        _camera_changed(_telescope_changed(pack, fitted), copied),
        values=replace(pack.values, init_samplers=init_samplers),
    )

    return _with_noun_phrase(
        changed, TELESCOPE, FITTED_MODEL, "the fitted model of {holder}"
    )


# As `NAMED_CAMERA_MAGNIFICATION_ASKED`, its cameras named by models with
# lookalikes, so a lure of a named camera is a new one on a new telescope.
# Write it naming each camera's model.
NEAR_NAMED_CAMERAS = unweighted(
    asking_only(_cameras_named(PLAIN_PACK, (P1, P2, R1, Z9)), MAGNIFICATION)
)
NEAR_NAMED_CAMERA_MAGNIFICATION_ASKED = load(NEAR_NAMED_CAMERAS)


def _install_days(pack: Pack) -> Pack:
    """The pack whose telescope holds an install day, sessions a day apart.

    The install day is a `DayOffset` a question may ask. Its idle range is
    one day, so a log with no ETA dates session k k - 1 days after the
    first.
    """

    def dated(block: TypeBlock) -> TypeBlock:
        (install,) = block.inits
        provenance = {**install.provenance, INSTALLED_ON: Sampled()}
        rel = Rel(DayOffset, askable=True)

        return replace(
            block,
            relations={**block.relations, INSTALLED_ON: rel},
            inits=(replace(install, provenance=provenance),),
        )

    drawn = with_init_sampler(
        INSTALL_TELESCOPE,
        INSTALLED_ON,
        INSTALL_DAYS,
        _telescope_changed(pack, dated),
    )
    assert drawn.behaviour is not None
    daily = replace(drawn.behaviour, idle_range=(1, 1))

    return worded(replace(drawn, behaviour=daily))


def _cameras_stacked(pack: Pack) -> Pack:
    """The pack whose camera holds a magnification and mounts on a camera."""

    def stacked(block: TypeBlock) -> TypeBlock:
        (attach,) = block.inits
        # A camera has no lens kind for one mounted on it to copy.
        provenance = {
            **attach.provenance,
            OPTICS: Sampled(),
            MAGNIFICATION: Sampled(),
        }

        return replace(
            block,
            relations={**block.relations, MAGNIFICATION: Rel(Magnification)},
            links={MOUNTED_ON: frozenset({TELESCOPE, CAMERA})},
            inits=(replace(attach, provenance=provenance),),
        )

    return with_init_sampler(
        ATTACH_CAMERA,
        OPTICS,
        Choice((REFRACTOR,)),
        with_init_sampler(
            ATTACH_CAMERA,
            MAGNIFICATION,
            Choice((LOW, HIGH)),
            _with_noun_phrase(
                _camera_changed(pack, stacked),
                CAMERA,
                MAGNIFICATION,
                "the magnification of {holder}",
            ),
        ),
    )


# As `NEAR_NAMED_CAMERA_MAGNIFICATION_ASKED`, but a camera may be mounted on
# another, which holds a magnification too: a camera's path may end on
# either type. A camera has a condition, which the attach's gate reads of
# what it is mounted on. Write each camera naming its magnification.
STACKED_CAMERA_PACK = load_disabling(
    _cameras_stacked(_cameras_stated(NEAR_NAMED_CAMERAS)),
    CAMERA_LURE,
    CAMERA_ON_FAR_CAMERA,
    CAMERA_ON_FRESH_CAMERA,
    CAMERA_WITH_FRESH_CAMERA,
)

# As `NEAR_NAMED_CAMERA_MAGNIFICATION_ASKED`, but each camera copies its
# model from its telescope, so no new camera's is an edit of another's.
# Write it installing each telescope fitted for its camera's model.
COPIED_MODEL_NAMED_CAMERAS = _camera_models_copied(NEAR_NAMED_CAMERAS)
COPIED_MODEL_MAGNIFICATION_ASKED = load_disabling(
    COPIED_MODEL_NAMED_CAMERAS,
    CAMERA_ON_FAR_TELESCOPE,
    CAMERA_ON_FRESH_TELESCOPE,
)


def _near_mounts(
    pack: Pack, codes: type[NearMountCode] = NearMountCode
) -> Pack:
    """The pack whose telescopes' mount codes have lookalikes."""

    def zoned(block: TypeBlock) -> TypeBlock:
        relation = replace(block.relations[MOUNT_CODE], cls=codes)

        return replace(
            block, relations={**block.relations, MOUNT_CODE: relation}
        )

    return with_init_sampler(
        INSTALL_TELESCOPE,
        MOUNT_CODE,
        Choice(tuple(map(codes, sorted(codes.MEMBERS)))),
        _telescope_changed(pack, zoned),
    )


# A telescope's mount code may look like another's. Write it with
# `Writer(LOOKALIKE_PACK)`, naming each mount.
LOOKALIKE_PACK = load(_near_mounts(PLAIN_PACK))
# As `LOOKALIKE_PACK`, with the synthetic decoy weights.
DECOY_LOOKALIKE_PACK = load(_near_mounts(SYNTHETIC_PACK))
# As `LOOKALIKE_PACK`, asking a camera's model too, which, unlike its
# optics, two cameras may differ on: so at hops 1 a lookalike telescope's
# camera may be a lure.
LOOKALIKE_CAMERA_MODEL_ASKED = load(
    _camera_models_asked(_near_mounts(PLAIN_PACK))
)
# As `NEAR_NAMED_CAMERA_MAGNIFICATION_ASKED`, its telescopes' mount codes
# with lookalikes, so a telescope may be near the held one.
NEAR_MOUNT_NAMED_CAMERA_MAGNIFICATION_ASKED = load(
    _near_mounts(NEAR_NAMED_CAMERAS)
)
# As `NEAR_NAMED_CAMERA_MAGNIFICATION_ASKED`, from nine mount codes none
# near another, so many telescopes may be far from the held one.
FAR_MOUNT_NAMED_CAMERA_MAGNIFICATION_ASKED = load(
    _near_mounts(NEAR_NAMED_CAMERAS, FarMountCode)
)
# As `NEAR_NAMED_CAMERA_MAGNIFICATION_ASKED`, from the wide mount codes, so
# two telescopes far from the held one may still look like each other.
_WIDE_NAMED_CAMERAS = _near_mounts(NEAR_NAMED_CAMERAS, WideMountCode)
WIDE_MOUNT_NAMED_CAMERA_MAGNIFICATION_ASKED = load(_WIDE_NAMED_CAMERAS)
# As `NEAR_NAMED_CAMERA_MAGNIFICATION_ASKED`, but asking only a telescope's
# install day, sessions a day apart, and its mount codes the wide set, so a
# backbone holds more telescopes than the plain set has codes. Write it
# naming each camera's model, each telescope's mount and its install day.
_WIDE_INSTALL_DAYS = _install_days(_WIDE_NAMED_CAMERAS)
NEAR_NAMED_CAMERA_INSTALL_DAY_ASKED = load(
    asking_only(_WIDE_INSTALL_DAYS, INSTALLED_ON)
)
# As `NEAR_NAMED_CAMERA_INSTALL_DAY_ASKED`, asking only the magnification.
NEAR_NAMED_CAMERA_INSTALL_DAY_UNASKED = load(
    asking_only(_WIDE_INSTALL_DAYS, MAGNIFICATION)
)


def _attached_where(pack: Pack, where: Where) -> Pack:
    """The pack whose attach takes a telescope its filter passes."""

    attach = replace(ATTACH, roles={SCOPE: Existing(TELESCOPE, where=where)})
    behaviour = pack.behaviour
    assert behaviour is not None, "the pack has no intents"
    kept = tuple(
        intent for intent in behaviour.intents if intent.name != ATTACH.name
    )

    return replace(pack, behaviour=replace(behaviour, intents=(*kept, attach)))


# As `NEAR_NAMED_CAMERA_MAGNIFICATION_ASKED`, but a camera may be attached
# to a telescope that has one already: two cameras may share a telescope.
SHARED_SCOPE_NAMED_CAMERA_MAGNIFICATION_ASKED = load(
    _attached_where(NEAR_NAMED_CAMERAS, live)
)
# As `NEAR_NAMED_CAMERA_MAGNIFICATION_ASKED`, but no question names a
# telescope, so a telescope has no anchor to be near another's by.
UNNAMED_SCOPE_NAMED_CAMERA_MAGNIFICATION_ASKED = load(
    _telescope_changed(
        NEAR_NAMED_CAMERAS, lambda block: replace(block, nameable=False)
    )
)
# As `FAR_MOUNT_NAMED_CAMERA_MAGNIFICATION_ASKED`, but a camera is attached
# only to a telescope at low magnification, so none is attached to a
# telescope holding any other.
_LOW_SCOPE_NAMED_CAMERAS = _attached_where(
    _near_mounts(NEAR_NAMED_CAMERAS, FarMountCode),
    live & no_live_linked(CAMERA, MOUNTED_ON) & value(MAGNIFICATION, LOW),
)
LOW_SCOPE_NAMED_CAMERA_MAGNIFICATION_ASKED = load(_LOW_SCOPE_NAMED_CAMERAS)


# A telescope's magnification may be contested: from one version, to its two
# other values. Load it asking one relation, as `MAGNIFICATION_ASKED` does.
CONTESTABLE = _contestable(PLAIN_PACK, REFOCUS_TELESCOPE)
# As `NEAR_NAMED_CAMERA_MAGNIFICATION_ASKED`, but the observatory may refocus
# a telescope at any time, not only just after its install.
REFOCUSED_NAMED_CAMERA_MAGNIFICATION_ASKED = load(
    asking_only(_cameras_named(CONTESTABLE, (P1, P2, R1, Z9)), MAGNIFICATION)
)
# A telescope's focal length may be contested, but a step from 600 mm reaches
# only 700 mm. Write it with `focal_length_writer`.
CONTESTABLE_FOCAL_LENGTH = _contestable(_with_focal_length(), REFIT_TELESCOPE)
# A telescope's serial may be contested, to two of five, after top-ups too.
# Write it with `Writer(CONTESTABLE_SERIAL_PACK)`, naming each serial.
CONTESTABLE_SERIAL_PACK = load(_contestable(_with_serial(), RENUMBER_TELESCOPE))

# The observatory retires a telescope in use on its own, outside any arc, so
# a retirement mirrored has no window.
_RETIRING = plain_intents(RETIRE_LIVE)

# A telescope's condition may be contested: from observing, the observatory
# may send it for repair or retire it, neither of which the owner states.
# Only its condition is asked.
CONDITION_CONTESTABLE = load(
    asking_only(_contestable(_RETIRING, REPAIR_TELESCOPE), CONDITION)
)
# As above, but the astronomer is the one who sends a telescope for repair,
# so the two moves from observing share no initiator.
CONDITION_MOVES_APART = load(
    asking_only(
        _contestable(_RETIRING, REPAIR_TELESCOPE, ASTRONOMER.name), CONDITION
    )
)
# The plain pack asking only the condition: from observing, the owner states
# a repair, so a retirement is the one move left to contest.
CONDITION_ONE_MOVE_LEFT = load(asking_only(_RETIRING, CONDITION))


def _refractor_finder(block: TypeBlock) -> TypeBlock:
    """The telescope installed with a refractor finder, never repaired."""

    (install,) = block.inits
    provenance = {**install.provenance, FINDER_LENS: Fixed(REFRACTOR)}

    return replace(block, inits=(replace(install, provenance=provenance),))


# As `CONDITION_CONTESTABLE`, but a telescope's finder is a refractor, which
# the repair's gate refuses, so a retirement is the one move left.
CONDITION_UNREPAIRABLE = load(
    asking_only(
        _contestable(
            _telescope_changed(_RETIRING, _refractor_finder), REPAIR_TELESCOPE
        ),
        CONDITION,
    )
)

DECOMMISSION_TELESCOPE = "DECOMMISSION_TELESCOPE"


def _decommissioned(pack: Pack) -> Pack:
    """The pack where a telescope in use may also be decommissioned, which
    retires it as a retirement does."""

    move = Move(DECOMMISSION_TELESCOPE, from_=(OBSERVING,), to=RETIRED)
    verbs = {
        **pack.wording.verbs,
        DECOMMISSION_TELESCOPE: "decommissioned {referent}",
    }

    return replace(
        _telescope_changed(
            pack,
            lambda block: replace(
                block, status_moves=(*block.status_moves, move)
            ),
        ),
        wording=replace(pack.wording, verbs=verbs),
    )


# From observing, the observatory may retire or decommission a telescope,
# neither of which the owner states; but both moves end retired, so the
# condition has one value to be contested to.
CONDITION_RETIRED_TWICE = load(
    asking_only(
        _contestable(_decommissioned(_RETIRING), DECOMMISSION_TELESCOPE),
        CONDITION,
    )
)


class Writer:
    """A base log of the synthetic pack written by hand, every value named.

    A command given an intent step is bound by that step's ETA, as one
    scenario generation ran.
    """

    def __init__(
        self,
        pack: LoadedPack = PACK,
        # The values every install writes of the relations a pack beyond the
        # synthetic one adds.
        installs_with: Mapping[str, ValueClass] | None = None,
    ) -> None:
        """Start an empty log of the pack, the synthetic one by default."""

        self._pack = pack
        self._installs_with = dict(installs_with or {})
        self._builder = LogBuilder(pack, id_seed=0)

    @property
    def log(self) -> Log:
        """The log written so far."""

        return self._builder.log

    @property
    def pack(self) -> LoadedPack:
        """The pack the log is written under."""

        return self._pack

    def install(
        self,
        session: int,
        mount: MountCode = NORTH,
        # None leaves the magnification unwritten, which legality allows.
        magnification: ValueClass | None = LOW,
        step: IntentStep | None = None,
        serial: Serial | None = None,
        installed_on: DayOffset | None = None,
    ) -> NodeId:
        """Install a telescope with a small mirror; return its id.

        Under `SERIAL_PACK`, name its serial; under a pack with an install
        day, its install day.
        """

        relations = self._pack.entity_types[TELESCOPE].relations
        assert serial is None or SERIAL in relations, "no serial in the pack"
        action = self._pack.action_types[INSTALL_TELESCOPE]
        assert isinstance(action, InitAction)
        writes = {
            **action.fixes,
            MOUNT_CODE: mount,
            MIRROR_SIZE: SMALL,
            **({} if magnification is None else {MAGNIFICATION: magnification}),
            **self._installs_with,
            **({} if serial is None else {SERIAL: serial}),
            **({} if installed_on is None else {INSTALLED_ON: installed_on}),
        }
        command = InitCommand(
            session, ASTRONOMER.name, INSTALL_TELESCOPE, writes=writes
        )
        (event, *_) = self._commit(command, step).records
        assert isinstance(event, InitEvent)

        return event.new_id

    def attach(
        self,
        scope: NodeId,
        session: int,
        step: IntentStep | None = None,
        # None for a pack whose cameras copy the model from the telescope.
        model: ValueClass | None = PINHOLE,
        # The role filter the command names for the telescope, if any.
        scope_filter: str | None = None,
        # Under `STACKED_CAMERA_PACK`, the camera's own magnification.
        magnification: ValueClass | None = None,
    ) -> NodeId:
        """Mount a camera, a pinhole by default, on the telescope; its id."""

        action = self._pack.action_types[ATTACH_CAMERA]
        assert isinstance(action, InitAction)

        command = InitCommand(
            session,
            ASTRONOMER.name,
            ATTACH_CAMERA,
            writes={
                **action.fixes,
                **({} if model is None else {MODEL: model}),
                **(
                    {}
                    if magnification is None
                    else {MAGNIFICATION: magnification}
                ),
            },
            links={MOUNTED_ON: scope},
            filters={} if scope_filter is None else {MOUNTED_ON: scope_filter},
        )
        (event, *_) = self._commit(command, step).records
        assert isinstance(event, InitEvent)

        return event.new_id

    def refocus(
        self,
        scope: NodeId,
        session: int,
        magnification: ValueClass,
        step: IntentStep | None = None,
    ) -> None:
        """Set the telescope's magnification."""

        command = MutateCommand(
            session,
            ASTRONOMER.name,
            REFOCUS_TELESCOPE,
            referent=scope,
            value=magnification,
        )
        self._commit(command, step)

    def refit(
        self, scope: NodeId, session: int, focal_length: ValueClass
    ) -> None:
        """Set the telescope's focal length, under `FOCAL_LENGTH_PACK`."""

        command = MutateCommand(
            session,
            ASTRONOMER.name,
            REFIT_TELESCOPE,
            referent=scope,
            value=focal_length,
        )
        self._commit(command)

    def renumber(self, scope: NodeId, session: int, serial: Serial) -> None:
        """Set the telescope's serial, under `SERIAL_PACK`."""

        command = MutateCommand(
            session,
            ASTRONOMER.name,
            RENUMBER_TELESCOPE,
            referent=scope,
            value=serial,
        )
        self._commit(command)

    def repair(
        self, scope: NodeId, session: int, step: IntentStep | None = None
    ) -> None:
        """Send the telescope for repair."""

        command = MutateCommand(
            session,
            ASTRONOMER.name,
            REPAIR_TELESCOPE,
            referent=scope,
        )
        self._commit(command, step)

    def retire(
        self, scope: NodeId, session: int, step: IntentStep | None = None
    ) -> None:
        """Retire the telescope, which no move brings back."""

        command = MutateCommand(
            session,
            ASTRONOMER.name,
            RETIRE_TELESCOPE,
            referent=scope,
        )
        self._commit(command, step)

    def bring_back(
        self, scope: NodeId, session: int, step: IntentStep | None = None
    ) -> None:
        """Bring the telescope back from repair."""

        command = MutateCommand(
            session,
            OBSERVATORY.name,
            RETURN_TELESCOPE,
            referent=scope,
        )
        self._commit(command, step)

    def read(self, scope: NodeId, session: int) -> None:
        """Have the logbook re-state the telescope's values."""

        self._commit(
            ReadCommand(session, OBSERVATORY.name, LOGBOOK, entity=scope)
        )

    def _commit(
        self,
        command: InitCommand | MutateCommand | ReadCommand,
        step: IntentStep | None = None,
    ) -> AcceptedCommand:
        """Decide and commit the command, failing if it is refused."""

        run = self._builder.dry_run()
        outcome = run.decide(command, step)
        assert isinstance(outcome, AcceptedCommand), outcome
        self._builder.commit(run)

        return outcome


def focal_length_writer(pack: LoadedPack = FOCAL_LENGTH_PACK) -> Writer:
    """A writer of a focal length pack, installing each telescope at 600 mm."""

    return Writer(pack, installs_with={FOCAL_LENGTH: FOCAL_LENGTHS.at(0)})


def focal_length_backbone(*refits: int) -> tuple[Log, NodeId]:
    """A telescope at 600 mm refitted a session apart, then six sessions."""

    writer = focal_length_writer()
    scope = writer.install(1)
    other = writer.install(1, SOUTH)
    for session, length in enumerate(refits, start=2):
        writer.refit(scope, session, FocalLength(Decimal(length)))

    # Each later session reads the other telescope, not this one, so no READ
    # pins where a top-up of this one may go, and the other's focal length
    # could take a top-up only after the last of them.
    for session in range(2 + len(refits), 8 + len(refits)):
        writer.read(other, session)

    return writer.log, scope


def serial_backbone(
    renumbers: tuple[Serial, ...], later: tuple[Serial, ...]
) -> Log:
    """A telescope at S1 renumbered a session apart, then more installed.

    The later telescopes, one per serial, are installed together in the next
    session and read in each of four after it, so only the first's serial is
    left for a top-up.
    """

    mounts = (SOUTH, EAST)
    assert len(later) <= len(mounts), "a mount code is taken"

    writer = Writer(SERIAL_PACK)
    scope = writer.install(1, NORTH, serial=SERIALS[0])
    for session, serial in enumerate(renumbers, start=2):
        writer.renumber(scope, session, serial)

    installed = 2 + len(renumbers)
    others = [
        writer.install(installed, mount, serial=serial)
        for mount, serial in zip(mounts[: len(later)], later, strict=True)
    ]
    for session in range(installed + 1, installed + 5):
        for other in others:
            writer.read(other, session)

    return writer.log


def one_version_backbone() -> tuple[Log, NodeId]:
    """A telescope set to low in session 1, then given a camera, repaired."""

    writer = Writer()
    scope = writer.install(1, magnification=LOW)
    writer.attach(scope, 2)
    writer.repair(scope, 3)

    return writer.log, scope


# Only a telescope's magnification is asked, so it is every target.
MAGNIFICATION_ASKED = load(asking_only(CONTESTABLE, MAGNIFICATION))


def _observed_after_install(name: str, action: str) -> Intent:
    """An arc taking the action a session or two after an install."""

    # The observatory takes it, as the logbook says, so the owner states
    # none of it and a conflict may mirror it.

    return Intent(
        name,
        roles={},
        steps=(
            INSTALL_STEP,
            MutateStep(
                action,
                referent=SCOPE,
                initiator=OBSERVATORY.name,
                source=LOGBOOK,
                after=(1, 2),
                then=DROP,
            ),
        ),
    )


# As `MAGNIFICATION_ASKED`, where the observatory also refocuses a telescope
# a session or two after its install: two steps a conflict may mirror, one
# with a window, one without.
REFOCUSED_AFTER_INSTALL = _observed_after_install(
    "installed_then_refocused", REFOCUS_TELESCOPE
)
NARROW_MAGNIFICATION_ASKED = load(
    asking_only(
        _contestable(plain_intents(REFOCUSED_AFTER_INSTALL), REFOCUS_TELESCOPE),
        MAGNIFICATION,
    )
)
# As `CONDITION_CONTESTABLE`, where the observatory also sends a telescope
# for repair a session or two after its install.
REPAIRED_SOON_AFTER_INSTALL = _observed_after_install(
    "installed_then_repaired", REPAIR_TELESCOPE
)
CONDITION_NARROW_CONTESTABLE = load(
    asking_only(
        _contestable(
            plain_intents(RETIRE_LIVE, REPAIRED_SOON_AFTER_INSTALL),
            REPAIR_TELESCOPE,
        ),
        CONDITION,
    )
)
# The decoy pack refocusing a telescope only after a new camera is mounted
# on it, so no injection may refocus one.
REFOCUSED_AFTER_ATTACHING = load_disabling(
    refocused_after_attaching(), mutates=(REFOCUS_TELESCOPE,)
)
# As it, with no decoys, asking only the magnification a refocus writes.
REFOCUSED_AFTER_ATTACHING_MAGNIFICATION_ASKED = load_disabling(
    asking_only(unweighted(refocused_after_attaching()), MAGNIFICATION),
    mutates=(REFOCUS_TELESCOPE,),
)
# As `MAGNIFICATION_ASKED`, with the mount codes of `LOOKALIKE_PACK`.
LOOKALIKE_MAGNIFICATION_ASKED = load(
    asking_only(_near_mounts(CONTESTABLE), MAGNIFICATION)
)


# Focal lengths from 600 mm to 1100 mm by 100 mm: six, so a pair can hold
# four versions and leave two for a lure and its update.
WIDE_FOCAL_LENGTHS = Range(
    FocalLength, Decimal(600), Decimal(1100), Decimal(100)
)


def _lookalike_focal_lengths() -> Pack:
    """The near mount codes, with only a focal length asked, of six."""

    stepped = with_step_sampler(
        TELESCOPE,
        FOCAL_LENGTH,
        Step(WIDE_FOCAL_LENGTHS, Decimal(100), Decimal(100)),
        pack=_near_mounts(_with_focal_length()),
    )
    # A lure is installed at any length, so one off the pair's is left.
    every = tuple(map(WIDE_FOCAL_LENGTHS.at, range(WIDE_FOCAL_LENGTHS.size())))
    drawn = with_init_sampler(
        INSTALL_TELESCOPE, FOCAL_LENGTH, Choice(every), stepped
    )

    return asking_only(drawn, FOCAL_LENGTH)


# A telescope's mount code may look like another's, and only its focal
# length is asked, with room at every versions level for lures and their
# updates. Write it with `focal_length_lure_backbone`.
LOOKALIKE_FOCAL_LENGTH_ASKED = load(_lookalike_focal_lengths())


# As `LOOKALIKE_MAGNIFICATION_ASKED`, with the wider mount codes, so that
# telescopes can crowd an anchor's every edit.
WIDE_LOOKALIKE_PACK = load(
    asking_only(_near_mounts(CONTESTABLE, WideMountCode), MAGNIFICATION)
)
# As `WIDE_LOOKALIKE_PACK`, drawing top-ups as decoys, so a task that
# places them reads the far bindings. Fresh-holder lures are weighted too
# only because a pack weighting decoys must weight every multi-step recipe.
WIDE_DECOY_PACK = load(
    asking_only(
        _near_mounts(
            with_decoy_weights(
                {RecipeName.TOP_UP: 1, RecipeName.LURE_FRESH_HOLDER: 1},
                CONTESTABLE,
            ),
            WideMountCode,
        ),
        MAGNIFICATION,
    )
)
# As `FOCAL_LENGTH_PACK`, asking only a telescope's focal length, with nine
# mount codes no two of which look alike, so as many telescopes can each be
# a target with no lure. Write it with `focal_length_writer`.
FAR_FOCAL_LENGTH_PACK = load(
    _near_mounts(asking_only(_with_focal_length(), FOCAL_LENGTH), FarMountCode)
)
# As `WIDE_LOOKALIKE_PACK`, but no two telescopes share a mount code.
SCOPED_LOOKALIKE_PACK = load(
    asking_only(_near_mounts(CONTESTABLE, ScopedWideMountCode), MAGNIFICATION)
)


def crowded(
    *taken: MountCode, pack: LoadedPack = WIDE_LOOKALIKE_PACK
) -> tuple[Log, NodeId]:
    """A telescope at A1, and these of its edits taken by telescopes.

    Under `WIDE_LOOKALIKE_PACK` unless named, where A1's near edits are A2,
    B1 and C1. Each telescope taken shares A1's low, so it is no lure of A1,
    and is refocused, so it holds two versions and is no target at one.
    """

    writer = Writer(pack)
    (first, *_) = taken
    scope = writer.install(1, type(first)("A1"), magnification=LOW)
    others = [writer.install(1, mount, magnification=LOW) for mount in taken]
    for other in others:
        writer.refocus(other, 2, HIGH)

    return writer.log, scope


def _installed_with(pack: Pack, relation: str, value: ValueClass) -> Pack:
    """The pack whose install fixes the telescope's relation to the value."""

    def fixing(block: TypeBlock) -> TypeBlock:
        (install,) = block.inits
        provenance = {**install.provenance, relation: Fixed(value)}

        return replace(block, inits=(replace(install, provenance=provenance),))

    # A fixed relation is drawn by no sampler.
    values = pack.values
    init_samplers = {
        key: sampler
        for key, sampler in values.init_samplers.items()
        if key != (INSTALL_TELESCOPE, relation)
    }
    unsampled = replace(
        pack, values=replace(values, init_samplers=init_samplers)
    )

    return _telescope_changed(unsampled, fixing)


# As `LOOKALIKE_MAGNIFICATION_ASKED`, but every telescope is installed at
# A1, so an INIT keeps no edit of A1.
INSTALLED_AT_A1 = load(
    asking_only(
        _installed_with(_near_mounts(CONTESTABLE), MOUNT_CODE, A1),
        MAGNIFICATION,
    )
)
# As `LOOKALIKE_MAGNIFICATION_ASKED`, but every telescope is installed at
# low, so no INIT makes a lure of a telescope at low.
INSTALLED_AT_LOW = load(
    asking_only(
        _installed_with(_near_mounts(CONTESTABLE), MAGNIFICATION, LOW),
        MAGNIFICATION,
    )
)
# As `INSTALLED_AT_LOW`, but every telescope's magnification is drawn,
# from low alone: no INIT makes a lure of a telescope at low, though the
# pack fixes nothing that says so.
DRAWN_AT_LOW = load(
    asking_only(
        with_init_sampler(
            INSTALL_TELESCOPE,
            MAGNIFICATION,
            Choice((LOW,)),
            _near_mounts(CONTESTABLE),
        ),
        MAGNIFICATION,
    )
)


def _without_intents(pack: Pack, *names: str) -> Pack:
    """The pack with its intents of these names left out."""

    behaviour = pack.behaviour
    assert behaviour is not None, "the pack has no intents"
    kept = tuple(
        intent for intent in behaviour.intents if intent.name not in names
    )

    return replace(pack, behaviour=replace(behaviour, intents=kept))


def _installed_only_by(intent: Intent, *disabled: RecipeBinding) -> LoadedPack:
    """As `LOOKALIKE_MAGNIFICATION_ASKED`, a telescope installed only so.

    The pack disables the pairs given, whose shapes no other install makes.
    """

    lookalikes = _near_mounts(CONTESTABLE)
    behaviour = lookalikes.behaviour
    assert behaviour is not None, "the pack has no intents"
    installs = {INSTALL.name, INSTALL_AND_REFOCUS.name, INSTALL_AND_ATTACH.name}
    kept = tuple(
        other for other in behaviour.intents if other.name not in installs
    )
    pack = replace(
        lookalikes, behaviour=replace(behaviour, intents=(*kept, intent))
    )

    return load_disabling(
        unweighted(asking_only(pack, MAGNIFICATION)), *disabled
    )


# As `LOOKALIKE_MAGNIFICATION_ASKED`, but no install forces a step after it:
# a lure is injected alone.
UNTAILED_LOOKALIKE_PACK = load_disabling(
    unweighted(
        asking_only(
            _without_intents(
                _near_mounts(CONTESTABLE), INSTALL_AND_ATTACH.name
            ),
            MAGNIFICATION,
        )
    ),
    TELESCOPE_WITH_FRESH_CAMERA,
)

# A telescope is installed only with a camera, whose arc forces it: no INIT
# of a telescope forces nothing after.
INSTALLED_WITH_A_CAMERA = _installed_only_by(INSTALL_AND_ATTACH)


def _third_camera_model(pack: Pack) -> Pack:
    """The pack whose cameras take one of three models."""

    def widened(block: TypeBlock) -> TypeBlock:
        model = replace(block.relations[MODEL], cls=ThirdCameraModel)

        return replace(block, relations={**block.relations, MODEL: model})

    return with_init_sampler(
        ATTACH_CAMERA,
        MODEL,
        Choice((THIRD_PINHOLE, THIRD_REFLEX, THIRD_RANGEFINDER)),
        _camera_changed(pack, widened),
    )


# As `LOOKALIKE_CAMERA_MODEL_ASKED`, with a third camera model, so that the
# cameras of two lures and the named telescope's may all differ. Write it
# naming each camera's model.
THIRD_MODEL_CAMERA_MODEL_ASKED = load(
    _third_camera_model(_camera_models_asked(_near_mounts(PLAIN_PACK)))
)
# As `LOOKALIKE_CAMERA_MODEL_ASKED`, with the wider mount codes, so that
# telescopes can crowd an anchor's every edit.
WIDE_LOOKALIKE_CAMERA_MODEL_ASKED = load(
    _camera_models_asked(_near_mounts(PLAIN_PACK, WideMountCode))
)
# As `LOOKALIKE_CAMERA_MODEL_ASKED`, but no install forces a camera, so no
# arc makes a telescope and then a camera on it.
UNTAILED_CAMERA_MODEL_ASKED = load_disabling(
    unweighted(
        _camera_models_asked(
            _without_intents(_near_mounts(PLAIN_PACK), INSTALL_AND_ATTACH.name)
        )
    ),
    TELESCOPE_WITH_FRESH_CAMERA,
)


# A telescope's install forces, a few sessions on, one of three ends: its
# return from a repair it never went to, which no dry run passes; a refocus;
# or a camera mounted on it.
INSTALL_AND_DECIDE = Intent(
    "install_and_decide",
    roles={SCOPE: Created(where=live)},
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
                    ),
                    weight=6,
                ),
                Alt(
                    (
                        MutateStep(
                            REFOCUS_TELESCOPE,
                            referent=SCOPE,
                            initiator=OBSERVATORY.name,
                            source=LOGBOOK,
                        ),
                    ),
                    weight=3,
                ),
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
                ),
            ),
            after=(1, 2),
            then=FORCE,
            eta=(1, 7),
        ),
    ),
)
DECIDED_AFTER_INSTALL = _installed_only_by(
    INSTALL_AND_DECIDE, TELESCOPE_WITH_FRESH_CAMERA
)

# A telescope's install forces a repair, a few sessions on, of another
# telescope the arc binds: a tail no lure binds.
INSTALL_AND_REPAIR_ANOTHER = Intent(
    "install_and_repair_another",
    roles={OTHER_SCOPE: Existing(TELESCOPE, where=live)},
    steps=(
        INSTALL_STEP,
        MutateStep(
            REPAIR_TELESCOPE,
            referent=OTHER_SCOPE,
            initiator=ASTRONOMER.name,
            after=(1, 2),
            then=FORCE,
        ),
    ),
)
INSTALLED_BY_ANOTHERS_REPAIR = _installed_only_by(
    INSTALL_AND_REPAIR_ANOTHER, TELESCOPE_LURE, TELESCOPE_WITH_FRESH_CAMERA
)

# A telescope's install forces a READ of it a few sessions on: a step that
# fills no slot, so no lure carries it.
INSTALL_AND_READ = Intent(
    "install_and_read",
    roles={SCOPE: Created(where=live)},
    steps=(
        INSTALL_STEP,
        DisclosureStep(
            SCOPE,
            initiator=OBSERVATORY.name,
            source=LOGBOOK,
            after=(1, 2),
            then=FORCE,
        ),
    ),
)
INSTALLED_THEN_READ = _installed_only_by(
    INSTALL_AND_READ, TELESCOPE_LURE, TELESCOPE_WITH_FRESH_CAMERA
)

# A telescope's install forces its repair a few sessions on, and the repair
# its return a few more on: a tail of two step groups.
INSTALL_REPAIR_AND_RETURN = Intent(
    "install_repair_and_return",
    roles={SCOPE: Created(where=live)},
    steps=(
        INSTALL_STEP,
        MutateStep(
            REPAIR_TELESCOPE,
            referent=SCOPE,
            initiator=ASTRONOMER.name,
            after=(1, 2),
            then=FORCE,
        ),
        MutateStep(
            RETURN_TELESCOPE,
            referent=SCOPE,
            initiator=OBSERVATORY.name,
            source=LOGBOOK,
            after=(1, 2),
            then=FORCE,
        ),
    ),
)
REPAIRED_AFTER_INSTALL = _installed_only_by(
    INSTALL_REPAIR_AND_RETURN, TELESCOPE_WITH_FRESH_CAMERA
)


# A telescope's install forces its return, a few sessions on, from a repair
# it never went to: a tail no dry run passes.
INSTALL_AND_RETURN = Intent(
    "install_and_return",
    roles={SCOPE: Created(where=live)},
    steps=(
        INSTALL_STEP,
        MutateStep(
            RETURN_TELESCOPE,
            referent=SCOPE,
            initiator=OBSERVATORY.name,
            source=LOGBOOK,
            after=(1, 2),
            then=FORCE,
        ),
    ),
)
RETURNED_AFTER_INSTALL = _installed_only_by(
    INSTALL_AND_RETURN, TELESCOPE_WITH_FRESH_CAMERA
)


def twin_backbone(*, room: bool = False) -> tuple[Log, NodeId, NodeId]:
    """Two lookalike telescopes, at low and at high; return the log and both.

    Under `LOOKALIKE_PACK`, each is the other's lure on the magnification,
    and on no other relation, where the two agree. With room, a third, far
    from both, runs the log on to session 4, so a top-up has sessions.
    """

    writer = Writer(LOOKALIKE_PACK)
    scope = writer.install(1, A1, magnification=LOW)
    twin = writer.install(2, A2, magnification=HIGH)
    if room:
        far = writer.install(3, C9, magnification=LOW)
        writer.refocus(far, 4, HIGH)

    return writer.log, scope, twin


def _update_decoys(entry: RecipeName) -> LoadedPack:
    """The synthetic pack asking only magnifications, with one update decoy."""

    # Every double-disclosure decoy agrees: a fresh value, like a top-up's.
    # A weighted mix weighs every multi-step recipe, and a fresh holder's
    # INITs take no update slot.
    weights: dict[str, float] = {entry: 1, RecipeName.LURE_FRESH_HOLDER: 1}

    return load(
        with_conflict_weight(
            0,
            base=with_decoy_weights(
                weights, base=asking_only(SYNTHETIC_PACK, MAGNIFICATION)
            ),
        )
    )


def _double_disclosure_decoys(
    relation: str,
    conflict_weight: float,
    contested: Pack | None,
    *,
    disabled: Iterable[str] = (),
) -> LoadedPack:
    """The pack asking a relation, its decoys double disclosures."""

    # Conflicts are drawn by the weight, on what `contested` lets be
    # contested; None leaves the synthetic pack, where the owner states every
    # change. A fresh holder's lure is weighed, as every weighted mix must,
    # but no camera is named, so it finds no binding.

    weights: dict[str, float] = {RecipeName.LURE_FRESH_HOLDER: 1}
    base = SYNTHETIC_PACK if contested is None else contested

    # Warning of disabling exactly the MUTATEs named.
    return load_disabling(
        with_conflict_weight(
            conflict_weight,
            base=with_decoy_weights(weights, base=asking_only(base, relation)),
        ),
        mutates=disabled,
    )


# A telescope's magnification may be contested.
_MAGNIFICATION_CONTESTED = _contestable(SYNTHETIC_PACK, REFOCUS_TELESCOPE)
# A telescope's condition may be contested: from observing, the observatory
# may send it for repair or retire it, neither of which the owner states.
_CONDITION_CONTESTED = _contestable(
    with_intents(RETIRE_LIVE, base=SYNTHETIC_PACK), REPAIR_TELESCOPE
)

# Every double-disclosure decoy a conflict, asking a magnification, which a
# far telescope's may take too. Write with `contestable_scopes`.
CONFLICT_DECOYS = _double_disclosure_decoys(
    MAGNIFICATION, 1, _MAGNIFICATION_CONTESTED
)
# As above, a quarter of them conflicts, the rest agreeing: a share apart
# from its complement, so the two are never mistaken for each other.
QUARTER_CONFLICT_DECOYS = _double_disclosure_decoys(
    MAGNIFICATION, 0.25, _MAGNIFICATION_CONTESTED
)
# Every double-disclosure decoy a conflict, asking a condition: from
# observing, the owner states a repair, so no far telescope's condition has
# two moves left to contest, but its magnification does.
CONDITION_CONFLICT_DECOYS = _double_disclosure_decoys(
    CONDITION, 1, _MAGNIFICATION_CONTESTED
)
# Every double-disclosure decoy a conflict, asking a condition, which a far
# telescope's may take too: a status, so the conflict seals its entity.
STATUS_CONFLICT_DECOYS = _double_disclosure_decoys(
    CONDITION, 1, _CONDITION_CONTESTED
)
# Every double-disclosure decoy drawn a conflict, which no pair may take.
UNCONTESTABLE_CONFLICT_DECOYS = _double_disclosure_decoys(
    MAGNIFICATION, 1, None
)
# Every double-disclosure decoy agreeing, asking a condition.
AGREEING_CONDITION_DECOYS = _double_disclosure_decoys(
    CONDITION, 0, _MAGNIFICATION_CONTESTED
)
# As above, with nothing contestable and a telescope refocused only after a
# new camera is mounted on it, so no injection may refocus one.
AGREEING_REFOCUSED_AFTER_ATTACHING = _double_disclosure_decoys(
    CONDITION, 0, refocused_after_attaching(), disabled=(REFOCUS_TELESCOPE,)
)


def contestable_scopes(pack: LoadedPack, *, magnified: bool = True) -> Log:
    """Three telescopes far apart, then sessions to contest them in."""

    # Whichever is asked, the other two are far. The last two are installed
    # each in a session of its own, and read in it. A camera on the first,
    # read in each later session, runs the log on with no telescope read, so
    # a decoy has sessions. Unmagnified, none holds a magnification.

    writer = Writer(pack)
    magnification = LOW if magnified else None
    scope = writer.install(1, magnification=magnification)
    for session, mount in ((2, SOUTH), (3, EAST)):
        far = writer.install(session, mount, magnification=magnification)
        writer.read(far, session)
    camera = writer.attach(scope, 4)
    for session in range(5, 8):
        writer.read(camera, session)

    return writer.log


# Each update decoy a top-up, or a lure's update. Write with `two_of_three`.
TOP_UP_DECOYS = _update_decoys(RecipeName.TOP_UP)
LURE_UPDATE_DECOYS = _update_decoys(RecipeName.LURE_UPDATE)


def two_of_three() -> Log:
    """Two telescopes far apart, each set to two of the three magnifications.

    Whichever is asked, the other's one magnification left is one the asked
    pair holds: a top-up decoy may write it, a lure's update decoy may not,
    and once it is written the other telescope has none left. A camera on
    the first, read in the last session, runs the log on with no telescope
    read, so a decoy has sessions.
    """

    writer = Writer()
    first = writer.install(1, magnification=LOW)
    second = writer.install(2, SOUTH, magnification=LOW)
    writer.refocus(first, 2, EXTREME)
    writer.refocus(second, 3, HIGH)
    camera = writer.attach(first, 4)
    writer.read(camera, 5)

    return writer.log


def no_lookalike_backbone(
    pack: LoadedPack = LOOKALIKE_MAGNIFICATION_ASKED, *, last: int = 4
) -> tuple[Log, NodeId]:
    """A telescope at A1, set to low, with no lookalike; then sessions.

    Under `LOOKALIKE_MAGNIFICATION_ASKED` unless named, up to the last
    session. A far telescope at C9, whose code has no near edit, is read in
    each later session, so no top-up of it fits and no lure of it can be
    made.
    """

    writer = Writer(pack)
    scope = writer.install(1, A1, magnification=LOW)
    far = writer.install(1, C9, magnification=LOW)
    for session in range(2, last + 1):
        writer.read(far, session)

    return writer.log, scope


def magnification_backbone(
    *,
    read_in: int | None = None,
    retired: bool = False,
    last: int = 5,
    pack: LoadedPack = MAGNIFICATION_ASKED,
) -> tuple[Log, NodeId]:
    """A telescope set to low in session 1, then sessions up to the last.

    Under `MAGNIFICATION_ASKED` unless named. Another telescope is read in
    each later session, the last too, so its magnification is no target.
    The first may be read in one of them, and then retired there.
    """

    writer = Writer(pack)
    scope = writer.install(1, magnification=LOW)
    other = writer.install(1, SOUTH)
    for session in range(2, last + 1):
        writer.read(other, session)
        if session == read_in:
            writer.read(scope, session)
            if retired:
                writer.retire(scope, session)

    return writer.log, scope


def serial_left_to_contest() -> tuple[Log, NodeId]:
    """A telescope at S1 beside one holding S5, then five sessions.

    Under `CONTESTABLE_SERIAL_PACK`. The other telescope is read in each of
    them, so its serial is no target.
    """

    writer = Writer(CONTESTABLE_SERIAL_PACK)
    scope = writer.install(1, NORTH, serial=SERIALS[0])
    other = writer.install(1, SOUTH, serial=SERIALS[-1])
    for session in range(2, 7):
        writer.read(other, session)

    return writer.log, scope


def condition_backbone(
    pack: LoadedPack, *, attached_in: int | None = None
) -> tuple[Log, NodeId]:
    """A telescope installed observing, then four sessions.

    Another telescope is read in each later session, the last too, so its
    condition is no target. The first may be given a camera in one of them,
    which touches the telescope but not its condition.
    """

    writer = Writer(pack)
    scope = writer.install(1)
    other = writer.install(1, SOUTH)
    for session in range(2, 6):
        writer.read(other, session)
        if session == attached_in:
            writer.attach(scope, session)

    return writer.log, scope


def focal_length_lure_backbone(*, last: int = 8) -> tuple[Log, NodeId]:
    """A telescope at A1 at 600 mm, with no lookalike, to the last session."""

    # A far telescope at C9 is read in each later session, so no top-up of it
    # fits and no lure of it can be made.
    writer = Writer(
        LOOKALIKE_FOCAL_LENGTH_ASKED,
        installs_with={FOCAL_LENGTH: WIDE_FOCAL_LENGTHS.at(0)},
    )
    scope = writer.install(1, A1)
    far = writer.install(1, C9)
    for session in range(2, last + 1):
        writer.read(far, session)

    return writer.log, scope


# As `NEAR_NAMED_CAMERA_MAGNIFICATION_ASKED`, but no arc starts by mounting a
# camera on a telescope that exists, so a lure of a camera never links to a
# far holder and always comes with a new telescope.
UNMOUNTABLE_NAMED_CAMERA_MAGNIFICATION_ASKED = load_disabling(
    _without_intents(NEAR_NAMED_CAMERAS, ATTACH.name),
    CAMERA_ON_FAR_TELESCOPE,
)
# As `LOW_SCOPE_NAMED_CAMERA_MAGNIFICATION_ASKED`, but no install forces a
# camera, so a camera's lure that no far telescope takes has no new one to
# fall back on.
UNTAILED_LOW_SCOPE_NAMED_CAMERA_MAGNIFICATION_ASKED = load_disabling(
    _without_intents(_LOW_SCOPE_NAMED_CAMERAS, INSTALL_AND_ATTACH.name),
    CAMERA_ON_FRESH_TELESCOPE,
)


def named_camera(
    pack: LoadedPack = NEAR_NAMED_CAMERA_MAGNIFICATION_ASKED,
    *,
    mount: MountCode = NORTH,
    crowd: tuple[MountCode, ...] = (),
    last: int = 7,
) -> Log:
    """The log of a P1 camera on a telescope at low, read up to the last.

    Low telescopes at the crowd's mount codes stand beside it.
    """

    # Where cameras copy their model, the telescope is fitted for it.
    copied = FITTED_MODEL in pack.entity_types[TELESCOPE].relations
    writer = Writer(pack, installs_with={FITTED_MODEL: P1} if copied else None)
    scope = writer.install(1, mount, magnification=LOW)
    for other in crowd:
        writer.install(1, other, magnification=LOW)
    writer.attach(scope, 2, model=None if copied else P1)
    for session in range(3, last + 1):
        writer.read(scope, session)

    return writer.log
