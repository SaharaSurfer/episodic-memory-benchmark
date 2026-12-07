from collections.abc import Callable
from dataclasses import replace

from mbench.packs.checks.rules import Check
from mbench.packs.declared import (
    EventStep,
    InitStep,
    IntentStep,
    MutateStep,
    OneOf,
    Pack,
    SpeakerBlock,
    Step,
)
from mbench.packs.loader import load
from mbench.packs.spec import Source, SourceKind
from tests.packs.base.behaviour import BEHAVIOUR, LOGBOOK, SYNTHETIC_PACK
from tests.packs.base.errors import load_error
from tests.packs.base.pack import (
    ASTRONOMER,
    BASE_PACK,
    OBSERVATORY,
    SOURCES,
    STARGAZER,
)

NO_EQUAL_PAIR = "no pair of sources has equal authority"
NO_OTHER_SOURCE = "no value relation is stated by another source"

STARGAZER_AUTHORITY = next(
    source.authority for source in SOURCES if source.id == STARGAZER.id
)

# The observatory's keeper, who says aloud what its logbook would record.
KEEPER = replace(STARGAZER, id=LOGBOOK, represents=OBSERVATORY.name)


def _logbook_spoken(
    pack: Pack, authority: int, keeper: SpeakerBlock = KEEPER
) -> Pack:
    """The pack with its logbook the keeper's voice, of this authority."""

    dialogue = pack.dialogue
    sources = tuple(
        Source(LOGBOOK, SourceKind.SPEAKER, authority)
        if source.id == LOGBOOK
        else source
        for source in dialogue.sources
    )
    speakers: tuple[SpeakerBlock, ...] = (*dialogue.speakers, keeper)
    # The keeper is named by its persona, so the logbook loses its noun.
    source_nouns = {
        source: noun
        for source, noun in pack.wording.source_nouns.items()
        if source != LOGBOOK
    }

    return replace(
        pack,
        dialogue=replace(dialogue, speakers=speakers, sources=sources),
        wording=replace(pack.wording, source_nouns=source_nouns),
    )


def _restated_step(step: Step, picked: Callable[[EventStep], bool]) -> Step:
    """The step, stated by the stargazer if it is an event step picked."""

    if isinstance(step, InitStep | MutateStep) and picked(step):
        return replace(step, source=STARGAZER.id)

    return step


def _restated(
    step: IntentStep, picked: Callable[[EventStep], bool]
) -> IntentStep:
    """The intent step, each event step picked in it stated by the stargazer."""

    if not isinstance(step, OneOf):
        return _restated_step(step, picked)

    alternatives = tuple(
        replace(
            alternative,
            steps=tuple(
                _restated_step(inner, picked) for inner in alternative.steps
            ),
        )
        for alternative in step.alternatives
    )

    return replace(step, alternatives=alternatives)


def _stated_by_stargazer(
    picked: Callable[[EventStep], bool] = lambda _: True,
) -> Pack:
    """The synthetic pack, each event step picked stated by the stargazer."""

    intents = tuple(
        replace(
            intent,
            steps=tuple(_restated(step, picked) for step in intent.steps),
        )
        for intent in BEHAVIOUR.intents
    )

    return replace(
        SYNTHETIC_PACK, behaviour=replace(BEHAVIOUR, intents=intents)
    )


def _is_mutate(step: EventStep) -> bool:
    """Whether the step writes an existing entity, not makes a new one."""

    return isinstance(step, MutateStep)


def test_sources_of_distinct_authority_and_no_document_are_refused() -> None:
    pack = _logbook_spoken(SYNTHETIC_PACK, authority=STARGAZER_AUTHORITY + 1)

    error = load_error(pack)

    (failure,) = error.failures
    assert error.checks == {Check.EVERY_GRID_CELL_BUILDABLE}
    assert failure.names == (NO_EQUAL_PAIR,)


def test_two_speakers_of_equal_authority_make_a_pair() -> None:
    load(_logbook_spoken(SYNTHETIC_PACK, authority=STARGAZER_AUTHORITY))


def test_the_synthetic_pack_passes_by_one_document_pairing_with_itself() -> (
    None
):
    # Its sources differ in authority, so only the logbook twice pairs.
    authorities = [
        source.authority for source in SYNTHETIC_PACK.dialogue.sources
    ]
    assert len(set(authorities)) == len(authorities)

    load(SYNTHETIC_PACK)


def test_a_pack_whose_owner_states_every_relation_is_refused() -> None:
    error = load_error(_stated_by_stargazer())

    (failure,) = error.failures
    assert error.checks == {Check.EVERY_GRID_CELL_BUILDABLE}
    assert failure.names == (NO_OTHER_SOURCE,)


def test_another_source_stating_only_new_entities_is_refused() -> None:
    # The logbook still states each camera attached, but a new entity has
    # no earlier value to contest.
    pack = _stated_by_stargazer(picked=_is_mutate)

    error = load_error(pack)

    (failure,) = error.failures
    assert error.checks == {Check.EVERY_GRID_CELL_BUILDABLE}
    assert failure.names == (NO_OTHER_SOURCE,)


def test_any_speaker_for_the_owner_counts_as_the_owner() -> None:
    # The keeper talks for the astronomer, so every step the logbook states
    # is the owner's own.
    for_the_owner = replace(KEEPER, represents=ASTRONOMER.name)
    pack = _logbook_spoken(
        SYNTHETIC_PACK, authority=STARGAZER_AUTHORITY, keeper=for_the_owner
    )

    error = load_error(pack)

    (failure,) = error.failures
    assert error.checks == {Check.EVERY_GRID_CELL_BUILDABLE}
    assert failure.names == (NO_OTHER_SOURCE,)


def test_a_pack_failing_both_halves_reports_both() -> None:
    pack = _logbook_spoken(
        _stated_by_stargazer(),
        authority=STARGAZER_AUTHORITY + 1,
    )

    error = load_error(pack)

    assert error.checks == {Check.EVERY_GRID_CELL_BUILDABLE}
    assert [failure.names for failure in error.failures] == [
        (NO_EQUAL_PAIR,),
        (NO_OTHER_SOURCE,),
    ]


def test_a_pack_with_no_behaviour_block_is_not_judged() -> None:
    # It has no framings, so the owner-rule half would refuse it too.
    load(_logbook_spoken(BASE_PACK, authority=STARGAZER_AUTHORITY + 1))
