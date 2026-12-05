import random
from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import cast

from mbench.core.folds.graph import Graph
from mbench.core.records.frozen import freeze_fields
from mbench.core.records.ids import NodeId
from mbench.core.records.log import InitEvent, Log
from mbench.core.values.protocol import ValueClass, Zone, ZonedValueClass
from mbench.packs.spec import LoadedPack

# An entity's anchor: each part's value.
type AnchorValues = Mapping[str, ValueClass]
# Each entity's anchor, by creation: dicts keep their insertion order.
type Anchors = Mapping[NodeId, AnchorValues]


@dataclass(frozen=True)
class Anchor:
    """How a question names an entity: its type and its anchor's values."""

    type: str
    values: Mapping[str, ValueClass]

    def __post_init__(self) -> None:
        """Hold the values read-only."""

        freeze_fields(self)


def anchor_of(graph: Graph, pack: LoadedPack, entity: NodeId) -> Anchor | None:
    """The entity's anchor, read off the graph; None if a part is unsaid."""

    entity_type = next(
        each.type for each in graph.entity_nodes() if each.id == entity
    )
    parts = pack.entity_types[entity_type].anchor
    values = _anchor_values(graph, entity, parts)

    # A mention is written from every part, so a part short is no anchor.
    if values.keys() != set(parts):
        return None

    return Anchor(entity_type, values)


def _anchor_values(
    graph: Graph, entity: NodeId, parts: tuple[str, ...]
) -> dict[str, ValueClass]:
    """Each part's value on the entity, of the parts the graph shows."""

    # An anchor part is never extended, so its one value node is its value.
    return {
        part: chain[-1].value
        for part in parts
        if (chain := graph.update_chain((entity, part)))
    }


def named_by(anchor: Anchor, graph: Graph) -> frozenset[NodeId]:
    """Every entity of the graph the anchor could name: alike on each part."""

    # A part of a zoned class is alike within its same zone, any other
    # part by equality; an entity lacking a part is never alike.
    def alike(entity: NodeId, part: str, value: ValueClass) -> bool:
        """Whether the entity's value of the part reads as the anchor's."""

        chain = graph.update_chain((entity, part))
        if not chain:
            return False
        theirs = chain[-1].value
        if isinstance(value, ZonedValueClass):
            return value.zone(cast(ZonedValueClass, theirs)) is Zone.SAME
        return value == theirs

    return frozenset(
        each.id
        for each in graph.entity_nodes()
        if each.type == anchor.type
        and all(
            alike(each.id, part, value) for part, value in anchor.values.items()
        )
    )


@dataclass(frozen=True)
class Edit:
    """A near edit of an anchor: the part changed, and its new value."""

    part: str
    value: ValueClass


def anchors(log: Log, graph: Graph, pack: LoadedPack) -> Mapping[str, Anchors]:
    """Per nameable type, each entity's anchor in the graph, by creation."""

    found: dict[str, dict[NodeId, AnchorValues]] = defaultdict(dict)

    for record in log.records:
        if not isinstance(record, InitEvent):
            continue
        entity_type = pack.action_types[record.action_type].referent_type
        declared = pack.entity_types[entity_type]
        # Only a type a question may name has zones, and lookalikes.
        if not declared.nameable:
            continue

        # A part the graph never shows makes the entity like no other.
        found[entity_type][record.new_id] = _anchor_values(
            graph, record.new_id, declared.anchor
        )

    return found


def near_entities(named: NodeId, of_type: Anchors) -> tuple[NodeId, ...]:
    """The entities in the named one's near zone, by creation."""

    mine = of_type.get(named)
    if mine is None:
        return ()

    return tuple(
        other
        for other, theirs in of_type.items()
        if other != named and in_near_zone(mine, theirs)
    )


def in_near_zone(mine: AnchorValues, theirs: AnchorValues) -> bool:
    """Whether the other anchor has one part near this one's, the rest same."""

    zones = _zones(mine, theirs)
    if zones is None:
        return False

    return (
        zones.count(Zone.NEAR) == 1 and zones.count(Zone.SAME) == len(zones) - 1
    )


def in_same_zone(mine: AnchorValues, theirs: AnchorValues) -> bool:
    """Whether the other anchor is indistinguishable from this one."""

    zones = _zones(mine, theirs)

    return zones is not None and all(zone is Zone.SAME for zone in zones)


def parts_apart(mine: AnchorValues, theirs: AnchorValues) -> int:
    """How many parts of the two anchors are not in each other's same zone."""

    zones = _zones(mine, theirs)
    assert zones is not None, (mine, theirs)

    return sum(zone is not Zone.SAME for zone in zones)


def _zones(mine: AnchorValues, theirs: AnchorValues) -> list[Zone] | None:
    """Each part's zone, seen from this anchor; None if the parts differ."""

    if mine.keys() != theirs.keys():
        return None

    # A nameable type's anchor parts all have zones: the pack refuses one
    # without at load.
    return [
        cast(ZonedValueClass, value).zone(cast(ZonedValueClass, theirs[part]))
        for part, value in mine.items()
    ]


def legal_false_anchor(
    false_anchor: AnchorValues,
    of_type: Anchors,
    named: NodeId,
    counted: frozenset[NodeId],
) -> bool:
    """Whether the anchor names no entity and has no uncounted lookalike."""

    # The counted are the lures the cell counts, the only entities besides
    # the named one that the anchor may be near.
    return all(
        not in_same_zone(false_anchor, theirs)
        and (
            entity == named
            or entity in counted
            or not in_near_zone(false_anchor, theirs)
        )
        for entity, theirs in of_type.items()
    )


def some_near_edit_legal(
    named: NodeId, of_type: Anchors, counted: frozenset[NodeId]
) -> bool:
    """Whether some near edit of the named entity's anchor is legal."""

    # Asks whether any is, not which, so it draws nothing.
    anchor = of_type[named]

    return any(
        legal_false_anchor(edited(anchor, edit), of_type, named, counted)
        for edit in _every_near_edit(anchor)
    )


def near_edits(anchor: AnchorValues, rng: random.Random) -> Iterator[Edit]:
    """Every near edit of the anchor, in a seeded order."""

    # The part is drawn uniformly, then its near values in a seeded order;
    # a part runs out before the next is drawn.
    parts = list(anchor)
    rng.shuffle(parts)

    for part in parts:
        edits = list(_edits_of(anchor, part))
        rng.shuffle(edits)
        yield from edits


def edited(anchor: AnchorValues, edit: Edit) -> AnchorValues:
    """The anchor with the edit's part set to its value."""

    return {**anchor, edit.part: edit.value}


def _every_near_edit(anchor: AnchorValues) -> Iterator[Edit]:
    """Every near edit of the anchor, part by part."""

    for part in anchor:
        yield from _edits_of(anchor, part)


def _edits_of(anchor: AnchorValues, part: str) -> Iterator[Edit]:
    """Every near edit of the anchor's part, in its value class's order."""

    for value in cast(ZonedValueClass, anchor[part]).near():
        yield Edit(part, value)
