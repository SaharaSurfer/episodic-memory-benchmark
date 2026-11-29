import random
from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import cast

from mbench.core.folds.graph import Graph
from mbench.core.records.ids import NodeId
from mbench.core.records.log import InitEvent, Log
from mbench.core.values.protocol import ValueClass, Zone, ZonedValueClass
from mbench.packs.spec import LoadedPack

# An entity's anchor: each part's value.
type AnchorValues = Mapping[str, ValueClass]
# Each entity's anchor, by creation: dicts keep their insertion order.
type Anchors = Mapping[NodeId, AnchorValues]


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

        # An anchor part is never extended, so its one value node is its
        # value; a part the graph never shows makes the entity like no other.
        values = {
            part: chain[-1].value
            for part in declared.anchor
            if (chain := graph.update_chain((record.new_id, part)))
        }
        found[entity_type][record.new_id] = values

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


def near_edits(anchor: AnchorValues, rng: random.Random) -> Iterator[Edit]:
    """Every near edit of the anchor, in a seeded order."""

    # The part is drawn uniformly, then its near values in a seeded order;
    # a part runs out before the next is drawn.
    parts = list(anchor)
    rng.shuffle(parts)

    for part in parts:
        values = list(cast(ZonedValueClass, anchor[part]).near())
        rng.shuffle(values)
        for value in values:
            yield Edit(part, value)


def edited(anchor: AnchorValues, edit: Edit) -> AnchorValues:
    """The anchor with the edit's part set to its value."""

    return {**anchor, edit.part: edit.value}
