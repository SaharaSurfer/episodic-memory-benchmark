from dataclasses import replace

import pytest

from mbench.core.values.protocol import ValueClass
from mbench.packs.declared import Init, Pack, TypeBlock
from mbench.packs.loader import load
from mbench.packs.spec import MutateAction
from tests.packs.base.pack import (
    BASE_PACK,
    CONDITION,
    REPAIR_GATE,
    REPAIR_TELESCOPE,
    RETIRE_TELESCOPE,
    RETURN_TELESCOPE,
    TELESCOPE,
    TELESCOPE_BLOCK,
)
from tests.packs.base.values import (
    OBSERVING,
    REPAIRING,
    RETIRED,
    STORED,
)

LOADED = load(BASE_PACK)


def _with_block(block: TypeBlock) -> Pack:
    """The base pack with its one type block swapped for this one."""

    return replace(BASE_PACK, types=(block,))


def test_a_move_loads_a_mutate_fixing_its_target_gated_on_its_sources() -> None:
    assert LOADED.action_types[RETIRE_TELESCOPE] == MutateAction(
        RETIRE_TELESCOPE,
        TELESCOPE,
        relation=CONDITION,
        gate={CONDITION: frozenset({OBSERVING, REPAIRING})},
        fixes=RETIRED,
    )


def test_a_moves_extra_gate_joins_its_source_gate() -> None:
    assert LOADED.action_types[REPAIR_TELESCOPE] == MutateAction(
        REPAIR_TELESCOPE,
        TELESCOPE,
        relation=CONDITION,
        gate={**REPAIR_GATE, CONDITION: frozenset({OBSERVING})},
        fixes=REPAIRING,
    )


@pytest.mark.parametrize(
    ("transition", "move"),
    [
        ((OBSERVING, REPAIRING), REPAIR_TELESCOPE),
        ((REPAIRING, OBSERVING), RETURN_TELESCOPE),
        ((OBSERVING, RETIRED), RETIRE_TELESCOPE),
        ((REPAIRING, RETIRED), RETIRE_TELESCOPE),
    ],
    ids=["repair", "return", "retire-observing", "retire-repairing"],
)
def test_the_lookup_finds_the_move_for_each_of_its_transitions(
    transition: tuple[ValueClass, ValueClass], move: str
) -> None:
    found = LOADED.action_for(TELESCOPE, CONDITION, transition)

    assert found is LOADED.action_types[move]


def test_an_entry_status_no_move_leaves_is_terminal() -> None:
    stored = Init(
        "STORE_TELESCOPE",
        entry=STORED,
        provenance=TELESCOPE_BLOCK.inits[0].provenance,
    )
    block = replace(TELESCOPE_BLOCK, inits=(*TELESCOPE_BLOCK.inits, stored))

    entity_type = load(_with_block(block)).entity_types[TELESCOPE]

    assert entity_type.terminal == {RETIRED, STORED}


def test_a_type_without_a_status_has_no_status_and_no_terminal() -> None:
    install = replace(TELESCOPE_BLOCK.inits[0], entry=None)
    relations = {
        name: rel
        for name, rel in TELESCOPE_BLOCK.relations.items()
        if name != CONDITION
    }
    block = replace(
        TELESCOPE_BLOCK,
        relations=relations,
        status=None,
        status_moves=(),
        inits=(install,),
    )

    entity_type = load(_with_block(block)).entity_types[TELESCOPE]

    assert entity_type.status is None
    assert entity_type.terminal == frozenset()
