from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from mbench.challenge._anchors import (
    AnchorValues,
    anchors,
    in_near_zone,
    in_same_zone,
)
from mbench.challenge._merge import Injection
from mbench.challenge._targets import Candidate, noisy_lookalikes
from mbench.core.folds.graph import Graph, fold_trace
from mbench.core.records.ids import NodeId
from mbench.core.records.log import InitEvent, Log
from mbench.packs.spec import LoadedPack


@dataclass(frozen=True)
class OnPaths:
    """The entities on the named entity's path or a lookalike's, read once."""

    # The named entity, its holder, and every lookalike and its path's end,
    # backbone and injected alike.
    entities: frozenset[NodeId]
    # Per nameable type, the anchors of those entities.
    anchors: Mapping[str, tuple[AnchorValues, ...]]


def on_paths(
    target: Candidate,
    log: Log,
    graph: Graph,
    pack: LoadedPack,
    injected: frozenset[NodeId],
) -> OnPaths:
    """Every entity on the target's path or a lookalike's, and its anchor."""

    # `graph` is the log folded, and `injected` every entity an injection
    # made. Every lookalike's path, a lure's or not: an entity near one
    # would look like a lookalike of it, which no key lists.
    lookalikes = noisy_lookalikes(target, log, graph, pack, injected)
    entities = {target.named, target.holder.entity} | {
        entity
        for lookalike in lookalikes
        for entity in (lookalike.entity, lookalike.end)
        if entity is not None
    }
    by_type = anchors(log, graph, pack)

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
    log: Log,
    pack: LoadedPack,
    entities: frozenset[NodeId],
    close: Mapping[str, tuple[AnchorValues, ...]],
) -> bool:
    """Whether one of the entities has an anchor not far from its type's."""

    # `close` is, per nameable type, the anchors to stay far from.
    by_type = anchors(log, fold_trace(log.records, pack), pack)

    return any(
        not far_from(of_type[entity], close.get(entity_type, ()))
        for entity_type, of_type in by_type.items()
        for entity in entities & of_type.keys()
    )


def made(injections: Iterable[Injection]) -> frozenset[NodeId]:
    """Every entity the injections made."""

    return frozenset(
        record.new_id
        for injection in injections
        for record in injection.accepted.records
        if isinstance(record, InitEvent)
    )
