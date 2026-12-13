from collections.abc import Mapping
from dataclasses import dataclass

from mbench.core.folds.dated_values import DatedValues
from mbench.core.folds.graph import Graph, evolve_trace
from mbench.core.records.ids import NodeId
from mbench.core.records.log import READ, Disclosure, Link, Log, SessionRow
from mbench.core.values.day_offset import DayOffset
from mbench.core.values.rendering import said_date, say, session_label
from mbench.packs.spec import LoadedPack, SourceKind, Wording


@dataclass(frozen=True)
class EntityView:
    """An entity as the broker names it, never by its `NodeId`."""

    # "E1" upward, in the order of the entities' first disclosures, session
    # by session.
    handle: str
    type: str
    # The type's mention template filled with the anchor parts.
    mention: str
    # Each anchor part's said form, in the type's anchor order.
    anchor_parts: tuple[str, ...]


@dataclass(frozen=True)
class Frame:
    """Who acted, how, and who says so: rendered, never a fact."""

    # An ActionType's name, or READ.
    action_type: str
    # The pack's verb phrase around `{referent}`; a READ has none.
    verb: str | None
    initiator: str
    source: str
    source_kind: SourceKind


@dataclass(frozen=True)
class DisclosureView:
    """One disclosure as the broker reads it, labelled within its session."""

    # "d1" upward within the session, in the log's order.
    label: str
    entity: EntityView
    relation: str
    # The value as the pack's render hint says it, a day offset as the date
    # it names. None for a link, which states an entity rather than a value.
    said: str | None
    # The entity a link points at; None for a value.
    target: EntityView | None
    frame: Frame
    # Whether it states one of its entity's anchor parts, which is said by
    # naming the entity rather than as a fact of its own.
    rider: bool

    @property
    def verbatim(self) -> tuple[str, ...]:
        """What a turn citing the disclosure must contain verbatim."""

        if self.target is not None:
            return self.target.anchor_parts
        # Only a link's said form is None, and a link has a target.
        assert self.said is not None

        return (self.said,)

    @property
    def anchors(self) -> tuple[str, ...]:
        """The anchor parts of its entity and of a link's target."""

        targets = () if self.target is None else self.target.anchor_parts

        return (*self.entity.anchor_parts, *targets)

    @property
    def sayable(self) -> tuple[str, ...]:
        """The forms a turn may say for it: its value and anchors."""

        said = () if self.said is None else (self.said,)

        return (*said, *self.anchors)


@dataclass(frozen=True)
class SessionView:
    """A session as the broker reads it: its label, date and disclosures."""

    label: str
    date: str
    disclosures: tuple[DisclosureView, ...]


def broker_view(log: Log, pack: LoadedPack) -> tuple[SessionView, ...]:
    """Every session of the log's table as the broker sees it, in order."""

    by_session: dict[int, list[Disclosure]] = {
        index: [] for index in log.sessions
    }
    for record in log.records:
        if isinstance(record, Disclosure):
            by_session[record.session].append(record)

    reader = _Reader(pack, log.sessions)
    views = []
    for index in sorted(log.sessions):
        day = log.sessions[index].date
        if day is None:
            raise ValueError(f"session {index} has no date")

        disclosures = by_session[index]
        # Anchor parts are folded through the whole session first, since a
        # rider may come after a disclosure that names its entity.
        said = [reader.fold(disclosure) for disclosure in disclosures]

        views.append(
            SessionView(
                label=session_label(index),
                date=said_date(day),
                disclosures=tuple(
                    reader.view(f"d{number}", disclosure, value)
                    for number, (disclosure, value) in enumerate(
                        zip(disclosures, said, strict=True), start=1
                    )
                ),
            )
        )

    return tuple(views)


class _Reader:
    """Reads disclosures, naming each entity by what is folded so far."""

    def __init__(
        self, pack: LoadedPack, sessions: Mapping[int, SessionRow]
    ) -> None:
        """Start with no entity seen, dating values by the session table."""

        if pack.wording is None:
            raise ValueError("the pack has no wording for the broker to read")

        self._pack = pack
        self._wording: Wording = pack.wording
        self._handles: dict[NodeId, str] = {}
        self._types: dict[NodeId, str] = {}
        self._parts: dict[NodeId, dict[str, str]] = {}
        self._sessions = sessions
        # The graph twin's graph, so a date is counted from the session the
        # graph twin counts it from.
        self._graph = Graph()

    def fold(self, disclosure: Disclosure) -> str | None:
        """Take what the disclosure says of its entity, and say its value."""

        entity = disclosure.entity
        if entity not in self._types:
            # As the graph fold types it: only an entity's first disclosure
            # is read, since a later one may be a READ, which no ActionType
            # of the pack frames.
            action = self._pack.action_types[disclosure.action_type]
            self._types[entity] = action.referent_type
            self._handles[entity] = f"E{len(self._handles) + 1}"
            self._parts[entity] = {}

        self._graph = evolve_trace(self._graph, disclosure, self._pack)
        said = self._said(disclosure)

        # A rider states a value, never a link, so only a link's `said` is
        # None: the check narrows the type and skips nothing a rider says.
        if said is not None and self._is_rider(disclosure):
            self._parts[entity][disclosure.relation] = said

        return said

    def view(
        self, label: str, disclosure: Disclosure, said: str | None
    ) -> DisclosureView:
        """The disclosure with its label, entity, said value and frame."""

        value = disclosure.value
        action_type = disclosure.action_type

        return DisclosureView(
            label=label,
            entity=self._entity(disclosure.entity),
            relation=disclosure.relation,
            said=said,
            target=(
                self._entity(value.target) if isinstance(value, Link) else None
            ),
            frame=Frame(
                action_type=action_type,
                verb=(
                    None
                    if action_type == READ
                    else self._wording.verbs[action_type]
                ),
                initiator=disclosure.initiator,
                source=disclosure.source,
                source_kind=self._pack.sources[disclosure.source].kind,
            ),
            rider=self._is_rider(disclosure),
        )

    def _said(self, disclosure: Disclosure) -> str | None:
        """The disclosure's value as said, once the graph has folded it."""

        value = disclosure.value
        if isinstance(value, Link):
            return None
        if not isinstance(value, DayOffset):
            return say(value)

        # The node the disclosure writes or re-says is the pair's latest one
        # of its value. Its date counts from the session that wrote it, never
        # from a later READ, as the graph twin dates it.
        node = next(
            node
            for node in self._graph.latest(
                (disclosure.entity, disclosure.relation)
            )
            if node.value == value
        )

        return say(DatedValues(self._graph, self._sessions).value(node.id))

    def _entity(self, entity: NodeId) -> EntityView:
        """The entity named by the anchor parts folded so far."""

        if entity not in self._types:
            raise ValueError(f"{entity} is named before it is disclosed")

        anchor = self._anchor(entity)
        parts = self._parts[entity]
        missing = [part for part in anchor if part not in parts]
        if missing:
            raise ValueError(
                f"{entity} is disclosed before its anchor parts {missing}"
            )

        entity_type = self._types[entity]

        return EntityView(
            handle=self._handles[entity],
            type=entity_type,
            mention=self._wording.mentions[entity_type].format(**parts),
            anchor_parts=tuple(parts[part] for part in anchor),
        )

    def _is_rider(self, disclosure: Disclosure) -> bool:
        """Whether the disclosure states one of its entity's anchor parts."""

        return not isinstance(
            disclosure.value, Link
        ) and disclosure.relation in self._anchor(disclosure.entity)

    def _anchor(self, entity: NodeId) -> tuple[str, ...]:
        """The relations that name the entity's type."""

        return self._pack.entity_types[self._types[entity]].anchor
