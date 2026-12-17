import warnings

import pytest

from mbench.core.folds.registry import Registry
from mbench.core.legality.predicate import Refusal, decide
from mbench.core.records.commands import InitCommand
from mbench.core.records.ids import IdAllocator
from mbench.core.values.factory import Factory
from mbench.packs.loader import load
from mbench.packs.spec import (
    Draw,
    EntityType,
    InitAction,
    MutateAction,
    Persona,
    Speaker,
)
from tests.dependency_rule import declared_names
from tests.packs.base.pack import (
    ASTRONOMER,
    BASE_PACK,
    CAMERA,
    CONDITION,
    FINDER_LENS,
    INSTALL_TELESCOPE,
    LENS_KIND,
    MAGNIFICATION,
    MAGNIFICATIONS,
    MIRROR_POOL,
    MIRROR_SIZE,
    MOUNT_CODE,
    MOUNT_CODES,
    REFOCUS_GATE,
    REFOCUS_TELESCOPE,
    STARGAZER,
    TELESCOPE,
)
from tests.packs.base.values import (
    HIGH,
    LOW,
    OBSERVING,
    REFLECTOR,
    REFRACTOR,
    RETIRED,
    Condition,
    LensKind,
    Magnification,
    MirrorSize,
    MountCode,
)
from tests.testpack.pack import LOADED_PACK as FINANCE_SUBSET

LOADED = load(BASE_PACK)


def test_the_base_pack_loads_with_no_error_and_no_warning() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load(BASE_PACK)


def test_an_init_loads_with_its_type_entry_status_and_fixed_values() -> None:
    action = LOADED.action_types[INSTALL_TELESCOPE]

    assert action == InitAction(
        INSTALL_TELESCOPE,
        TELESCOPE,
        fixes={
            CONDITION: OBSERVING,
            LENS_KIND: REFRACTOR,
            FINDER_LENS: REFLECTOR,
        },
    )


def test_an_extended_relation_loads_a_mutate_the_lookup_finds() -> None:
    action = LOADED.action_types[REFOCUS_TELESCOPE]
    found = LOADED.action_for(TELESCOPE, MAGNIFICATION, (LOW, HIGH))

    assert action == MutateAction(
        REFOCUS_TELESCOPE, TELESCOPE, relation=MAGNIFICATION, gate=REFOCUS_GATE
    )
    assert found is action


def test_the_loaded_action_types_are_the_declared_names_in_order() -> None:
    declared = [
        name for block in BASE_PACK.types for name in block.action_type_names()
    ]

    assert list(LOADED.action_types) == declared


def test_each_block_loads_as_one_entity_type() -> None:
    assert LOADED.entity_types.keys() == {TELESCOPE, CAMERA}


def test_a_block_loads_as_its_entity_type() -> None:
    assert LOADED.entity_types[TELESCOPE] == EntityType(
        TELESCOPE,
        relations={
            MOUNT_CODE: MountCode,
            LENS_KIND: LensKind,
            FINDER_LENS: LensKind,
            MIRROR_SIZE: MirrorSize,
            MAGNIFICATION: Magnification,
            CONDITION: Condition,
        },
        status=CONDITION,
        terminal=frozenset({RETIRED}),
        anchor=(MOUNT_CODE,),
        nameable=True,
        askable=frozenset({MIRROR_SIZE, MAGNIFICATION, CONDITION}),
    )


def test_an_askable_name_that_is_not_a_relation_of_the_type_is_refused() -> (
    None
):
    with pytest.raises(ValueError, match="'x'"):
        EntityType(
            "BROKEN",
            relations={CONDITION: Condition},
            askable=frozenset({"x"}),
        )


def test_an_own_date_that_is_not_a_relation_of_the_type_is_refused() -> None:
    # A pack built by hand skips the load checks, so the type guards itself.
    with pytest.raises(ValueError, match="dated by a relation it lacks"):
        EntityType("BROKEN", relations={CONDITION: Condition}, own_date="x")


# Only the INIT samplers have more than one entry, so only they show order.
def test_the_value_tables_are_the_declared_ones() -> None:
    declared = BASE_PACK.values

    assert list(LOADED.init_samplers.items()) == list(
        declared.init_samplers.items()
    )
    assert list(LOADED.step_samplers.items()) == list(
        declared.step_samplers.items()
    )
    assert list(LOADED.pools.items()) == list(declared.pools.items())


def test_the_dialogue_is_the_declared_one_in_order() -> None:
    declared = BASE_PACK.dialogue

    assert list(LOADED.actors.items()) == [
        (actor.name, actor) for actor in declared.actors
    ]
    assert list(LOADED.sources.items()) == [
        (source.id, source) for source in declared.sources
    ]
    assert list(LOADED.speakers) == [
        speaker.id for speaker in declared.speakers
    ]
    assert LOADED.owner == declared.owner
    assert LOADED.started_by == declared.started_by
    assert LOADED.occasion == declared.occasion


def test_a_loaded_speaker_is_as_declared_with_its_persona_files_lines() -> None:
    assert LOADED.speakers[STARGAZER.id] == Speaker(
        STARGAZER.id,
        represents=ASTRONOMER.name,
        role="an amateur astronomer who reports only what they observed",
        personas=(
            Persona(
                "Vela Quist",
                "A retired teacher who keeps a notebook of every clear night.",
            ),
            Persona(
                "Orrin Ash",
                "A night-shift nurse who talks about the weather before "
                "anything else.",
            ),
        ),
        draw=Draw.PER_SCENARIO,
        asks=True,
    )


def test_a_pack_with_no_intents_has_no_framings_and_no_role_filters() -> None:
    assert LOADED.framings == dict.fromkeys(LOADED.action_types, ())
    assert LOADED.role_filters == {}


def test_a_loaded_inits_command_is_filled_by_the_factory_and_accepted() -> None:
    unfilled = InitCommand(1, ASTRONOMER.name, INSTALL_TELESCOPE, writes={})

    filled = Factory(seed=3, pack=LOADED).fill(unfilled, Registry())

    assert isinstance(filled, InitCommand)
    assert filled.writes[LENS_KIND] == REFRACTOR
    assert filled.writes[FINDER_LENS] == REFLECTOR
    assert filled.writes[CONDITION] == OBSERVING
    assert filled.writes[MOUNT_CODE] in MOUNT_CODES.options
    assert filled.writes[MIRROR_SIZE] in MIRROR_POOL.members
    assert filled.writes[MAGNIFICATION] in MAGNIFICATIONS.options

    outcome = decide(filled, Registry(), LOADED, IdAllocator(seed=3))
    assert not isinstance(outcome, Refusal)


def test_the_fixture_shares_no_name_with_the_finance_subset() -> None:
    shared = declared_names(LOADED) & declared_names(FINANCE_SUBSET)

    assert shared == set()
