from collections.abc import Iterable, Mapping

from mbench.core.folds.registry import (
    Entry,
    Registry,
    Stamped,
    contested_relations,
)
from mbench.core.legality._refusal import Refusal
from mbench.core.legality.role_filters import Verdict, judge_gate
from mbench.core.values.contested import Contested, WorldValue
from mbench.core.values.protocol import UniquenessScope, ValueClass
from mbench.packs.spec import Gate, LoadedPack


def passes(entry: Entry, gate: Gate) -> bool:
    """Whether the entity holds every relation gated, admitted or contested."""

    # A new kind of read here must be added to `_legality_reads` in
    # `mbench/packs/spec.py`.
    # A gate cannot judge a conflict. The pack lists what gates read, so
    # sealing refuses the command instead.
    return judge_gate(entry, gate) is not Verdict.FAIL


def refuse_second_write(
    session: int, current: Mapping[str, Stamped]
) -> Refusal | None:
    """Refuse a write to a pair already written in the command's session."""

    for stamped in current.values():
        if stamped.session == session:
            return Refusal.PAIR_ALREADY_WRITTEN

    return None


def refuse_invalid_values(
    relations: Mapping[str, type[ValueClass]],
    stated: Iterable[tuple[str, ValueClass]],
) -> Refusal | None:
    """Refuse a value its relation's class does not hold, or holds invalid."""

    for relation, value in stated:
        if not fits(relations, relation, value):
            return Refusal.INVALID_VALUE

    return None


def fits(
    relations: Mapping[str, type[ValueClass]], relation: str, value: ValueClass
) -> bool:
    """Whether the relation is declared and the value is valid, of its class."""

    cls = relations.get(relation)

    # Exactly the class, not a subclass: a saved value is read back through
    # its tag, and a subclass may carry another tag than its relation's class.
    return cls is not None and type(value) is cls and value.is_valid()


def refuse_sealed(entry: Entry, relations: Iterable[str]) -> Refusal | None:
    """Refuse a command touching these relations if any is contested."""

    if not contested_relations(entry).isdisjoint(relations):
        return Refusal.PAIR_SEALED

    return None


def refuse_sealed_entity(entry: Entry, pack: LoadedPack) -> Refusal | None:
    """Refuse a write to an entity with no truth to read in its gates."""

    return Refusal.ENTITY_SEALED if entity_is_sealed(entry, pack) else None


def entity_is_sealed(entry: Entry, pack: LoadedPack) -> bool:
    """Whether a relation legality reads holds a contested value."""

    contested = contested_relations(entry)
    if not contested:
        return False

    return not contested.isdisjoint(pack.relations_legality_reads[entry.type])


def refuse_unchanged_value(
    writes: Mapping[str, WorldValue], current: Mapping[str, Stamped]
) -> Refusal | None:
    """Refuse a write of the value its pair already holds."""

    for relation, stamped in current.items():
        if writes[relation] == stamped.value:
            return Refusal.UNCHANGED_VALUE

    return None


def current_values(
    entry: Entry, writes: Mapping[str, WorldValue]
) -> Mapping[str, Stamped]:
    """The current stamped value of each pair the writes touch, if any."""

    return {
        relation: entry.values[relation]
        for relation in writes
        if relation in entry.values
    }


def refuse_taken_identifier(
    entity_type: str, written: Iterable[ValueClass], registry: Registry
) -> Refusal | None:
    """Refuse an identifier held in its scope, or written twice at once."""

    identifiers = [
        value for value in written if value.scope is not UniquenessScope.NONE
    ]
    if not identifiers:
        return None
    if len(set(identifiers)) < len(identifiers):
        return Refusal.IDENTIFIER_TAKEN

    # Terminal entities count, as the registry keeps them: a closed card's
    # number still names that card. Either side of a conflict may be what
    # the entity is called. A clash with a later record is that record's to
    # refuse, when replay reaches it.
    for entry in registry.entries():
        for stamped in entry.values.values():
            value = stamped.value
            for held in (
                value.members if isinstance(value, Contested) else (value,)
            ):
                # Equal values are of one class, so of one scope: a value
                # with none is no identifier, and is not compared.
                if (
                    held.scope is not UniquenessScope.NONE
                    and held in identifiers
                    and (
                        held.scope is UniquenessScope.SCENARIO
                        or entry.type == entity_type
                    )
                ):
                    return Refusal.IDENTIFIER_TAKEN

    return None
