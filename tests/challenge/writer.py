from collections.abc import Mapping
from dataclasses import replace
from decimal import Decimal

from mbench.core.log_builder import LogBuilder
from mbench.core.records.commands import InitCommand, MutateCommand, ReadCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import AcceptedCommand, InitEvent, IntentStep, Log
from mbench.core.values.protocol import ValueClass
from mbench.core.values.samplers import Choice
from mbench.packs.declared import Existing, Intent, MutateStep, Pack, Rel
from mbench.packs.loader import load
from mbench.packs.spec import InitAction, LoadedPack
from tests.packs.base.behaviour import (
    LOGBOOK,
    SCOPE,
    SYNTHETIC_PACK,
    with_intents,
)
from tests.packs.base.pack import (
    ASTRONOMER,
    ATTACH_CAMERA,
    CONDITION,
    INSTALL_TELESCOPE,
    MAGNIFICATION,
    MIRROR_SIZE,
    MODEL,
    MOUNT_CODE,
    MOUNTED_ON,
    OBSERVATORY,
    REFOCUS_TELESCOPE,
    REPAIR_TELESCOPE,
    RETIRE_TELESCOPE,
    RETURN_TELESCOPE,
    TELESCOPE,
)
from tests.packs.base.samplers import (
    FOCAL_LENGTH,
    FOCAL_LENGTHS,
    REFIT_TELESCOPE,
    REFOCUS,
    drawing_a_telescope_relation,
    with_step_sampler,
)
from tests.packs.base.values import (
    EAST,
    LOW,
    NORTH,
    PINHOLE,
    SERIALS,
    SMALL,
    SOUTH,
    FocalLength,
    MountCode,
    Serial,
)

PACK = load(SYNTHETIC_PACK)


def condition_unasked(pack: Pack = SYNTHETIC_PACK) -> LoadedPack:
    """The pack, loaded, with no question asking a telescope's condition."""

    return load(_unasked(pack, CONDITION))


def _unasked(pack: Pack, *relations: str) -> Pack:
    """The pack with no question asking these relations of a telescope."""

    types = []
    for block in pack.types:
        if block.name == TELESCOPE:
            unasked = {
                relation: replace(block.relations[relation], askable=False)
                for relation in relations
            }
            block = replace(block, relations={**block.relations, **unasked})
        types.append(block)

    return replace(pack, types=tuple(types))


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

    return with_intents(REFIT, base=stepped)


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
        with_intents(RENUMBER, base=stepped), MAGNIFICATION, CONDITION
    )


# A telescope's serial is a scoped identifier, one of five, and the only
# asked pair a top-up can write. Write it with `Writer(SERIAL_PACK)`, naming
# each install's serial.
SERIAL_PACK = load(_with_serial())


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

    def install(
        self,
        session: int,
        mount: MountCode = NORTH,
        magnification: ValueClass = LOW,
        step: IntentStep | None = None,
        serial: Serial | None = None,
    ) -> NodeId:
        """Install a telescope with a small mirror; return its id.

        Under `SERIAL_PACK`, name its serial.
        """

        relations = self._pack.entity_types[TELESCOPE].relations
        assert serial is None or SERIAL in relations, "no serial in the pack"
        action = self._pack.action_types[INSTALL_TELESCOPE]
        assert isinstance(action, InitAction)
        writes = {
            **action.fixes,
            MOUNT_CODE: mount,
            MIRROR_SIZE: SMALL,
            MAGNIFICATION: magnification,
            **self._installs_with,
            **({} if serial is None else {SERIAL: serial}),
        }
        command = InitCommand(
            session, ASTRONOMER.name, INSTALL_TELESCOPE, writes=writes
        )
        (event, *_) = self._commit(command, step).records
        assert isinstance(event, InitEvent)

        return event.new_id

    def attach(
        self, scope: NodeId, session: int, step: IntentStep | None = None
    ) -> NodeId:
        """Mount a pinhole camera on the telescope; return its id."""

        command = InitCommand(
            session,
            ASTRONOMER.name,
            ATTACH_CAMERA,
            writes={MODEL: PINHOLE},
            links={MOUNTED_ON: scope},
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


def focal_length_writer() -> Writer:
    """A writer of `FOCAL_LENGTH_PACK`, installing each telescope at 600 mm."""

    return Writer(
        FOCAL_LENGTH_PACK, installs_with={FOCAL_LENGTH: FOCAL_LENGTHS.at(0)}
    )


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
