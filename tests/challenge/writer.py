from dataclasses import replace

from mbench.core.log_builder import LogBuilder
from mbench.core.records.commands import InitCommand, MutateCommand, ReadCommand
from mbench.core.records.ids import NodeId
from mbench.core.records.log import AcceptedCommand, InitEvent, IntentStep, Log
from mbench.core.values.protocol import ValueClass
from mbench.packs.declared import Pack
from mbench.packs.loader import load
from mbench.packs.spec import InitAction, LoadedPack
from tests.packs.base.behaviour import LOGBOOK, SYNTHETIC_PACK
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
from tests.packs.base.values import (
    LOW,
    NORTH,
    PINHOLE,
    SMALL,
    MountCode,
)

PACK = load(SYNTHETIC_PACK)


def condition_unasked(pack: Pack = SYNTHETIC_PACK) -> LoadedPack:
    """The pack, loaded, with no question asking a telescope's condition."""

    types = []
    for block in pack.types:
        if block.name == TELESCOPE:
            unasked = replace(block.relations[CONDITION], askable=False)
            block = replace(
                block, relations={**block.relations, CONDITION: unasked}
            )
        types.append(block)

    return load(replace(pack, types=tuple(types)))


# Logs written with `PACK` hold under it too. A telescope's magnification is
# then the only asked pair a top-up can write, as its mirror size has no
# MUTATE, so a cell met with no injection has no other way to be built.
CONDITION_UNASKED = condition_unasked()


class Writer:
    """A base log of the synthetic pack written by hand, every value named.

    A command given an intent step is bound by that step's ETA, as one
    scenario generation ran.
    """

    def __init__(self) -> None:
        """Start an empty log."""

        self._builder = LogBuilder(PACK, id_seed=0)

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
    ) -> NodeId:
        """Install a telescope with a small mirror; return its id."""

        action = PACK.action_types[INSTALL_TELESCOPE]
        assert isinstance(action, InitAction)
        writes = {
            **action.fixes,
            MOUNT_CODE: mount,
            MIRROR_SIZE: SMALL,
            MAGNIFICATION: magnification,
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
