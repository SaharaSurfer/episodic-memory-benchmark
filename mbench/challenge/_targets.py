from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum, auto
from typing import TYPE_CHECKING

from mbench.challenge.spec import ChallengeSpec
from mbench.core.folds.graph import Graph, ValueNode
from mbench.core.records.ids import NodeId
from mbench.core.records.log import InitEvent, Log
from mbench.packs.spec import LoadedPack

# Imported for types alone: the recorder reads this module's reasons.
if TYPE_CHECKING:
    from mbench.challenge._recorder import Recorder


class FilterReason(StrEnum):
    """Why the feasibility filter refuses a candidate: its first failing row."""

    NOT_ASKABLE = auto()
    NOT_NAMEABLE = auto()
    TOO_MANY_VERSIONS = auto()
    GOLD_REPEATS_VERSION = auto()


@dataclass(frozen=True)
class Candidate:
    """A possible target at hops 0: the named entity, its pair's relation."""

    # The named entity, which at hops 0 also holds the value.
    entity: NodeId
    type: str
    relation: str
    # The backbone's value nodes on the pair, oldest first.
    chain: tuple[ValueNode, ...]


def candidates(
    base: Log, g_base: Graph, pack: LoadedPack
) -> tuple[Candidate, ...]:
    """Every pair holding a value in G_base, by creation, then relation."""

    listed: list[Candidate] = []

    # The log's order is fixed before any draw, unlike the ids it allocated.
    for record in base.records:
        if not isinstance(record, InitEvent):
            continue

        entity_type = pack.action_types[record.action_type].referent_type
        for relation in pack.entity_types[entity_type].relations:
            chain = g_base.update_chain((record.new_id, relation))
            if chain:
                listed.append(
                    Candidate(record.new_id, entity_type, relation, chain)
                )

    return tuple(listed)


def kept(
    listed: Sequence[Candidate],
    pack: LoadedPack,
    spec: ChallengeSpec,
    recorder: "Recorder",
) -> tuple[Candidate, ...]:
    """The candidates the filter keeps, in order, each judgement recorded."""

    passed: list[Candidate] = []

    for candidate in listed:
        reason = _first_refusal(candidate, pack, spec)
        recorder.judged(reason)
        if reason is None:
            passed.append(candidate)

    return tuple(passed)


def _first_refusal(
    candidate: Candidate, pack: LoadedPack, spec: ChallengeSpec
) -> FilterReason | None:
    """The candidate's first failing filter row, or None if it is kept."""

    for row in _ROWS:
        reason = row(candidate, pack, spec)
        if reason is not None:
            return reason

    return None


def _askable(
    candidate: Candidate, pack: LoadedPack, spec: ChallengeSpec
) -> FilterReason | None:
    """Refuse a relation no question may ask."""

    askable = pack.entity_types[candidate.type].askable

    return None if candidate.relation in askable else FilterReason.NOT_ASKABLE


def _nameable(
    candidate: Candidate, pack: LoadedPack, spec: ChallengeSpec
) -> FilterReason | None:
    """Refuse a named entity of a type no question may name."""

    nameable = pack.entity_types[candidate.type].nameable

    return None if nameable else FilterReason.NOT_NAMEABLE


def _versions_fit(
    candidate: Candidate, pack: LoadedPack, spec: ChallengeSpec
) -> FilterReason | None:
    """Refuse a pair the backbone already gave more values than the cell."""

    # Injection only adds values, so the cell can't be reached from above.
    if len(candidate.chain) > spec.versions:
        return FilterReason.TOO_MANY_VERSIONS

    return None


def _gold_fresh(
    candidate: Candidate, pack: LoadedPack, spec: ChallengeSpec
) -> FilterReason | None:
    """Refuse a backbone gold value that an older version also held."""

    # Short of the cell, gold is a top-up, which differs from every earlier
    # version by its recipe.
    if len(candidate.chain) < spec.versions:
        return None

    *older, gold = candidate.chain
    if gold.value in {node.value for node in older}:
        return FilterReason.GOLD_REPEATS_VERSION

    return None


type _Row = Callable[
    [Candidate, LoadedPack, ChallengeSpec], FilterReason | None
]

# In the order a candidate is judged: its reason is the first row it fails.
_ROWS: tuple[_Row, ...] = (_askable, _nameable, _versions_fit, _gold_fresh)
