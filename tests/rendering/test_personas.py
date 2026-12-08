from dataclasses import replace

from mbench.packs.spec import Draw, LoadedPack, Persona
from mbench.rendering.personas import session_personas
from tests.testpack.pack import LOADED_PACK

CUSTOMERS = tuple(
    Persona(name, "A placeholder background.")
    for name in ("Ada", "Bram", "Cleo", "Dov", "Edda", "Fen")
)
OPERATORS = tuple(
    Persona(name, "A placeholder background.")
    for name in ("Gus", "Hana", "Ivo", "Jun", "Kai", "Lea")
)

# The test pack's speakers, each with a pool of six.
PACK: LoadedPack = replace(
    LOADED_PACK,
    speakers={
        "customer": replace(
            LOADED_PACK.speakers["customer"],
            personas=CUSTOMERS,
            draw=Draw.PER_SCENARIO,
        ),
        "operator": replace(
            LOADED_PACK.speakers["operator"],
            personas=OPERATORS,
            draw=Draw.PER_SESSION,
        ),
    },
)


def test_a_speaker_drawn_per_scenario_keeps_its_persona_in_every_session() -> (
    None
):
    customers = {
        session_personas(PACK, 11, session)["customer"] for session in range(20)
    }

    assert len(customers) == 1


def test_a_speaker_drawn_per_session_can_differ_between_sessions() -> None:
    operators = {
        session_personas(PACK, 11, session)["operator"] for session in range(20)
    }

    assert len(operators) > 1


def test_two_scenario_seeds_can_give_different_personas() -> None:
    customers = {
        session_personas(PACK, seed, 0)["customer"] for seed in range(20)
    }

    assert len(customers) > 1


def test_the_draw_is_pinned_to_the_seed_and_the_session() -> None:
    # Written out, so a change to the persona streams' labels, which would
    # give every rendered batch new personas, shows here.
    drawn = session_personas(PACK, 11, 3)

    assert {speaker: persona.name for speaker, persona in drawn.items()} == {
        "customer": "Fen",
        "operator": "Lea",
    }
