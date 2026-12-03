from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from mbench.challenge._anchors import (
    Anchors,
    AnchorValues,
    in_near_zone,
    in_same_zone,
)
from mbench.challenge._merge import made
from mbench.challenge._partial_log import PartialMergedLog
from mbench.challenge._targets import Candidate, noisy_lookalikes
from mbench.core.records.ids import NodeId


@dataclass(frozen=True)
class OnPaths:
    """The entities on the named entity's path or a lookalike's, read once."""

    # The named entity, its holder, and every lookalike and its path's end,
    # backbone and injected alike.
    entities: frozenset[NodeId]
    # Per nameable type, the anchors of those entities.
    anchors: Mapping[str, tuple[AnchorValues, ...]]


def on_paths(target: Candidate, partial: PartialMergedLog) -> OnPaths:
    """Every entity on the target's path or a lookalike's, and its anchor."""

    # Read off the log as kept. Every lookalike's path, a lure's or not: an
    # entity near one would look like a lookalike of it, which no key lists.
    placed = partial.placed()
    lookalikes = noisy_lookalikes(
        target,
        placed.merged.log,
        partial.graph(),
        partial.pack,
        made(placed.injections),
        partial.date_problem(),
    )
    entities = {target.named, target.holder.entity} | {
        entity
        for lookalike in lookalikes
        for entity in (lookalike.entity, lookalike.end)
        if entity is not None
    }
    by_type = partial.anchors()

    return OnPaths(
        frozenset(entities),
        {
            entity_type: tuple(of_type[e] for e in entities if e in of_type)
            for entity_type, of_type in by_type.items()
        },
    )


def far_from(anchor: AnchorValues, close: Sequence[AnchorValues]) -> bool:
    """Whether the anchor is in no near or same zone of any close one."""

    # An entity with no anchor names nothing a question could confuse.
    return not anchor or not any(
        in_near_zone(anchor, theirs) or in_same_zone(anchor, theirs)
        for theirs in close
    )


def too_close(
    by_type: Mapping[str, Anchors],
    entities: frozenset[NodeId],
    close: Mapping[str, tuple[AnchorValues, ...]],
) -> bool:
    """Whether one of the entities has an anchor not far from its type's."""

    # `by_type` is, per nameable type, each entity's anchor in the log the
    # entities are in; `close`, per nameable type, the anchors to stay far
    # from.
    return any(
        not far_from(of_type[entity], close.get(entity_type, ()))
        for entity_type, of_type in by_type.items()
        for entity in entities & of_type.keys()
    )
