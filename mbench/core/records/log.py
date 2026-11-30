import datetime
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from itertools import chain

from mbench.core.records.commands import Command
from mbench.core.records.frozen import freeze_fields
from mbench.core.records.ids import NodeId
from mbench.core.values.contested import WorldValue
from mbench.core.values.protocol import ValueClass

# The action type of a disclosure that re-states current values, stated by no
# event and so named by the core rather than by a pack's ActionTypes.
READ = "READ"

# The action type of the event writing a conflict, which no ActionType could
# write: each of its two values is framed by the ActionType that writes it.
CONTEST = "CONTEST"


@dataclass(frozen=True)
class Link:
    """What a structural link's disclosure states: the entity it points at."""

    target: NodeId


@dataclass(frozen=True)
class InitEvent:
    """An event that creates an entity, writing its first values and links."""

    session: int
    initiator: str
    action_type: str
    new_id: NodeId
    writes: Mapping[str, ValueClass]
    # The entity each structural link points at, written here and never again.
    links: Mapping[str, NodeId] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Hold the writes and links read-only."""

        freeze_fields(self)


@dataclass(frozen=True)
class MutateEvent:
    """An event that writes one value of an existing entity."""

    session: int
    initiator: str
    action_type: str
    referent: NodeId
    writes: Mapping[str, WorldValue]

    def __post_init__(self) -> None:
        """Hold the one write read-only, refusing any other number of them."""

        freeze_fields(self)

        if len(self.writes) != 1:
            raise ValueError(
                f"a MUTATE writes one value, not {len(self.writes)}"
            )


@dataclass(frozen=True)
class Disclosure:
    """A source stating one value of one entity's relation in a session."""

    session: int
    source: str
    action_type: str
    initiator: str
    entity: NodeId
    relation: str
    value: ValueClass | Link
    # Unused for a link, which makes an edge, not a value node.
    node_id: NodeId


type Event = InitEvent | MutateEvent
type Record = Event | Disclosure


@dataclass(frozen=True)
class IntentStep:
    """Which step of which started intent produced an accepted command."""

    intent: str
    # The step's position in the intent's top-level steps.
    step: int
    # Started intents are numbered in start order, per scenario, from 1.
    instance: int


@dataclass(frozen=True)
class AcceptedCommand:
    """A command the predicate accepted, with the records it produced."""

    command: Command
    records: tuple[Record, ...]
    # Beside the records, never on one, so no fold or twin can read it;
    # absent for a command no intent produced.
    intent_step: IntentStep | None = None


def written_pairs(accepted: AcceptedCommand) -> Iterator[tuple[NodeId, str]]:
    """Every pair, entity and relation, the command's events write."""

    for record in accepted.records:
        match record:
            case InitEvent(new_id=entity) | MutateEvent(referent=entity):
                for relation in record.writes:
                    yield entity, relation


@dataclass(frozen=True)
class SessionRow:
    """One session's row of the table, tier and date are filled later."""

    index: int
    # The length tier's position among the config's tiers, shortest first.
    tier: int | None = None
    date: datetime.date | None = None


@dataclass(frozen=True)
class Log:
    """The accepted commands in order, and the sessions named by index."""

    accepted: tuple[AcceptedCommand, ...] = ()
    sessions: Mapping[int, SessionRow] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Hold the session table read-only."""

        freeze_fields(self)

    @property
    def records(self) -> tuple[Record, ...]:
        """Every accepted command's records, in order."""

        return tuple(
            chain.from_iterable(accepted.records for accepted in self.accepted)
        )

    def append(self, accepted: Iterable[AcceptedCommand]) -> "Log":
        """A new log with the commands added and a row per new session."""

        added = tuple(accepted)
        sessions = dict(self.sessions)

        # Rows come from records, so a command that produced none adds none.
        for accepted_command in added:
            for record in accepted_command.records:
                sessions.setdefault(record.session, SessionRow(record.session))

        return Log(self.accepted + added, sessions)
