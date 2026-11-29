import random
from dataclasses import dataclass
from enum import StrEnum, auto

from mbench.challenge._anchors import (
    Anchors,
    AnchorValues,
    Edit,
    anchors,
    edited,
    in_near_zone,
    in_same_zone,
    near_edits,
    parts_apart,
)
from mbench.challenge._targets import Candidate
from mbench.core.folds.graph import Graph
from mbench.core.records.ids import NodeId
from mbench.core.records.log import Log
from mbench.packs.spec import LoadedPack


class FalseAnchorRelation(StrEnum):
    """How a lure's anchor stands to the anchor an absent question names."""

    # In the false anchor's near zone.
    NEAR = auto()
    # Near on two parts: the lure and the edit changed different parts.
    TWO_PARTS = auto()
    # Far on the one part the lure and the edit both changed.
    FAR = auto()


@dataclass(frozen=True)
class LureRelation:
    """A counted lure, and how its anchor stands to the false anchor."""

    lure: NodeId
    relation: FalseAnchorRelation


@dataclass(frozen=True)
class Absence:
    """An absent question's named entity re-bound to an anchor none holds."""

    # The entity whose anchor was edited: scored as a lure, not counted.
    source_lure: NodeId
    edit: Edit
    # Per counted lure, by creation.
    lure_relations: tuple[LureRelation, ...]


def absence(
    target: Candidate,
    merged: Log,
    g_noisy: Graph,
    pack: LoadedPack,
    counted: frozenset[NodeId],
    rng: random.Random,
) -> Absence | None:
    """The named entity re-bound to a legal near edit; None if none."""

    # The counted lures are the ones the cell counts, backbone or injected.

    of_type = anchors(merged, g_noisy, pack)[target.named_type]
    named = of_type[target.named]

    for edit in near_edits(named, rng):
        false_anchor = edited(named, edit)
        if _legal(false_anchor, of_type, target.named, counted):
            relations = tuple(
                LureRelation(lure, _relation(false_anchor, of_type[lure]))
                for lure in of_type
                if lure in counted
            )
            return Absence(target.named, edit, relations)

    return None


def _legal(
    false_anchor: AnchorValues,
    of_type: Anchors,
    named: NodeId,
    counted: frozenset[NodeId],
) -> bool:
    """Whether the anchor names no entity and has no uncounted lookalike."""

    return all(
        not in_same_zone(false_anchor, theirs)
        and (
            entity == named
            or entity in counted
            or not in_near_zone(false_anchor, theirs)
        )
        for entity, theirs in of_type.items()
    )


def _relation(
    false_anchor: AnchorValues, lure: AnchorValues
) -> FalseAnchorRelation:
    """How the lure's anchor stands to the false anchor."""

    if in_near_zone(false_anchor, lure):
        return FalseAnchorRelation.NEAR

    # The lure and the false anchor are each one near edit of the named
    # entity's anchor, and never the same, so they differ on the part both
    # edits changed or on the two each changed.
    if parts_apart(false_anchor, lure) == 2:
        return FalseAnchorRelation.TWO_PARTS

    return FalseAnchorRelation.FAR
