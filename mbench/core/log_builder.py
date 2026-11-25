import copy
from collections.abc import Mapping
from dataclasses import dataclass, replace

from mbench.core.folds.registry import Registry, fold_world
from mbench.core.legality.predicate import Refusal, decide
from mbench.core.records.commands import Command
from mbench.core.records.ids import IdAllocator
from mbench.core.records.log import (
    AcceptedCommand,
    IntentStep,
    Log,
    SessionRow,
)
from mbench.core.values.factory import Factory, Fillable, FillRefusal
from mbench.packs.spec import LoadedPack


@dataclass(frozen=True)
class DryRunResult:
    """What a run that was never refused hands over to be committed.

    Nobody draws from a result's allocator: whoever needs to draw from it
    copies it first, so one result can be committed without a second copy.
    """

    # The log the run started at, compared by identity on commit.
    start: Log
    accepted: tuple[AcceptedCommand, ...]
    registry: Registry
    allocator: IdAllocator


class DryRun:
    """One candidate's steps, tried on copies of the builder's state."""

    def __init__(
        self,
        pack: LoadedPack,
        log: Log,
        registry: Registry,
        allocator: IdAllocator,
    ) -> None:
        """Start at the log's end, drawing ids from the allocator given."""

        self._pack = pack
        self._log = log
        self._registry = registry
        self._allocator = allocator
        self._accepted: tuple[AcceptedCommand, ...] = ()
        self._refused = False

    @property
    def accepted(self) -> tuple[AcceptedCommand, ...]:
        """The commands accepted so far, in order."""

        return self._accepted

    @property
    def registry(self) -> Registry:
        """The registry as of the last accepted step."""

        return self._registry

    def result(self) -> DryRunResult:
        """The run so far, with its own allocator copy, if never refused."""

        self._check_not_refused()

        # A copy, so later steps of this run draw nothing from the result's.
        return DryRunResult(
            start=self._log,
            accepted=self._accepted,
            registry=self._registry,
            allocator=copy.copy(self._allocator),
        )

    def fork(self) -> "DryRun":
        """A run going on from this one as it is, on its own copies."""

        self._check_not_refused()

        forked = DryRun(
            self._pack, self._log, self._registry, copy.copy(self._allocator)
        )
        # The registry and accepted commands are never changed in place, so
        # sharing them leaves each run's later steps apart.
        forked._accepted = self._accepted

        return forked

    def decide(
        self, command: Command, intent_step: IntentStep | None = None
    ) -> AcceptedCommand | Refusal:
        """Decide the command here, folding it in if it is accepted."""

        self._check_step(command)

        return self._decide(command, intent_step)

    def fill_and_decide(
        self,
        command: Fillable,
        factory: Factory,
        intent_step: IntentStep | None = None,
    ) -> AcceptedCommand | Refusal | FillRefusal:
        """Have the factory fill the command here, then decide it."""

        self._check_step(command)

        filled = factory.fill(command, self._registry)
        if isinstance(filled, Refusal | FillRefusal):
            self._refused = True
            return filled

        return self._decide(filled, intent_step)

    def _decide(
        self, command: Command, intent_step: IntentStep | None
    ) -> AcceptedCommand | Refusal:
        """The predicate's outcome, kept in the run with its intent step."""

        outcome = decide(command, self._registry, self._pack, self._allocator)
        if isinstance(outcome, Refusal):
            self._refused = True
            return outcome

        outcome = replace(outcome, intent_step=intent_step)

        self._registry = fold_world(outcome.records, self._pack, self._registry)
        self._accepted += (outcome,)

        return outcome

    def _check_not_refused(self) -> None:
        """Raise if a step of this run was refused."""

        if self._refused:
            raise ValueError("this dry run was refused")

    def _check_step(self, command: Command | Fillable) -> None:
        """Raise if the command cannot be this run's next step."""

        self._check_not_refused()

        # Replay cannot catch this: the merged log is sorted by session, which
        # would hide that later commands were chosen against another order.
        earlier = self._accepted or self._log.accepted
        if earlier and command.session < earlier[-1].command.session:
            raise ValueError(
                f"session {command.session} is before the last accepted "
                f"command's, {earlier[-1].command.session}"
            )


class LogBuilder:
    """A log under construction, with its registry and id allocator."""

    def __init__(
        self,
        pack: LoadedPack,
        id_seed: int,
        sessions: Mapping[int, SessionRow] | None = None,
    ) -> None:
        """Start a log over the pack with no commands and the session table."""

        self._pack = pack
        self._log = Log(sessions=sessions or {})
        self._registry = Registry()
        self._allocator = IdAllocator(id_seed)

    @property
    def log(self) -> Log:
        """The log as committed so far."""

        return self._log

    @property
    def registry(self) -> Registry:
        """The registry at the end of the log."""

        return self._registry

    def dry_run(self) -> DryRun:
        """A run from the end of the log, on its own copy of the allocator."""

        return DryRun(
            self._pack, self._log, self._registry, copy.copy(self._allocator)
        )

    def commit(self, run: DryRun) -> None:
        """Add the run's accepted commands to the log, unchanged."""

        result = run.result()

        # By identity: another builder's empty log equals this one's.
        if result.start is not self._log:
            raise ValueError("the log has moved on from this dry run's start")

        # Nothing to add, and a new log object would make other runs stale.
        if not result.accepted:
            return

        self._log = self._log.append(result.accepted)
        self._registry = result.registry
        self._allocator = result.allocator
