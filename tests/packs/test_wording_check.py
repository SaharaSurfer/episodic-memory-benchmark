from dataclasses import dataclass, replace
from typing import ClassVar

import pytest

from mbench.core.values.protocol import ValueClass
from mbench.core.values.samplers import Choice
from mbench.packs.checks.rules import Check
from mbench.packs.declared import Pack, Rel
from mbench.packs.loader import load
from tests.packs.base.behaviour import LOGBOOK
from tests.packs.base.errors import load_error
from tests.packs.base.pack import (
    BASE_PACK,
    CAMERA,
    CAMERA_BLOCK,
    INSTALL_TELESCOPE,
    MAGNIFICATION,
    MIRROR_SIZE,
    MOUNTED_ON,
    OBSERVATORY,
    REFOCUS_TELESCOPE,
    RETIRE_TELESCOPE,
    RETURN_TELESCOPE,
    STARGAZER,
    TELESCOPE,
    TELESCOPE_BLOCK,
    WORDING,
)
from tests.packs.base.samplers import (
    INSTALL_DAYS,
    drawing_a_telescope_relation,
    drawing_the_install_day,
)
from tests.packs.base.values import OBSERVING, REPAIRING, RETIRED
from tests.packs.base.wording import (
    with_init_phrase,
    with_mention,
    with_source_nouns,
    with_status_phrase,
    with_verb,
    with_wording,
    without_actor_noun,
    without_init_phrase,
    without_link_phrase,
    without_mention,
    without_noun_phrase,
    without_source_noun,
    without_status_phrase,
    without_type_noun,
    without_verbs,
)

EYEPIECE = "eyepiece"


@dataclass(frozen=True)
class Eyepiece(ValueClass):
    """A pack value class its author forgot to give a render hint."""

    tag: ClassVar[str] = "eyepiece"
    payload: str

    def is_valid(self) -> bool:
        """Any eyepiece is valid."""

        return True


# Drawn from an inline list, so the persona-name check meets the value too
# and must leave it to this check.
WITH_A_SILENT_EYEPIECE = drawing_a_telescope_relation(
    EYEPIECE, Rel(Eyepiece), Choice((Eyepiece("wide"),))
)


def _with_telescope_relation(relation: str, rel: Rel) -> Pack:
    """The base pack whose telescope declares this relation so."""

    telescope = replace(
        TELESCOPE_BLOCK,
        relations={**TELESCOPE_BLOCK.relations, relation: rel},
    )

    return replace(BASE_PACK, types=(telescope, CAMERA_BLOCK))


# The magnification is still refocused, but no longer asked about.
UPDATED_NOT_ASKABLE = replace(
    _with_telescope_relation(
        MAGNIFICATION,
        replace(TELESCOPE_BLOCK.relations[MAGNIFICATION], askable=False),
    ),
    wording=without_noun_phrase(TELESCOPE, MAGNIFICATION).wording,
)


@pytest.mark.parametrize(
    ("pack", "names"),
    [
        pytest.param(
            without_verbs(INSTALL_TELESCOPE),
            (INSTALL_TELESCOPE,),
            id="an-init-with-no-verb",
        ),
        pytest.param(
            without_verbs(RETIRE_TELESCOPE),
            (RETIRE_TELESCOPE,),
            id="a-status-move-with-no-verb",
        ),
        pytest.param(
            without_verbs(REFOCUS_TELESCOPE),
            (REFOCUS_TELESCOPE,),
            id="a-mutate-with-no-verb",
        ),
        pytest.param(
            with_verb(RETIRE_TELESCOPE, "retired the telescope"),
            (RETIRE_TELESCOPE, "retired the telescope"),
            id="a-verb-with-no-referent-slot",
        ),
        pytest.param(
            # A slot written with a typo is no `{referent}` slot.
            with_verb(RETIRE_TELESCOPE, "retired {referent"),
            (RETIRE_TELESCOPE, "retired {referent"),
            id="a-verb-whose-slot-is-not-closed",
        ),
        pytest.param(
            without_noun_phrase(TELESCOPE, MAGNIFICATION),
            (TELESCOPE, MAGNIFICATION),
            id="an-askable-relation-with-no-noun-phrase",
        ),
        pytest.param(
            UPDATED_NOT_ASKABLE,
            (TELESCOPE, MAGNIFICATION),
            id="an-updated-relation-not-askable-with-no-noun-phrase",
        ),
        pytest.param(
            without_init_phrase(CAMERA),
            (CAMERA, "INIT phrase"),
            id="a-type-with-an-init-and-no-init-phrase",
        ),
        pytest.param(
            with_init_phrase(TELESCOPE, "the telescope was installed"),
            (TELESCOPE, "the telescope was installed"),
            id="an-init-phrase-with-no-referent-slot",
        ),
        pytest.param(
            with_init_phrase(TELESCOPE, "{referent} was installed on {mount}"),
            (TELESCOPE, "{referent} was installed on {mount}"),
            id="an-init-phrase-with-another-slot",
        ),
        pytest.param(
            without_status_phrase(TELESCOPE, REPAIRING),
            (TELESCOPE, str(REPAIRING)),
            id="a-status-a-move-writes-with-no-status-phrase",
        ),
        pytest.param(
            # The entry status is worded too, as a move returns to it.
            without_status_phrase(TELESCOPE, OBSERVING),
            (TELESCOPE, str(OBSERVING)),
            id="an-entry-status-a-move-returns-to-with-no-status-phrase",
        ),
        pytest.param(
            with_status_phrase(TELESCOPE, RETIRED, "it was retired"),
            (TELESCOPE, str(RETIRED), "it was retired"),
            id="a-status-phrase-with-no-referent-slot",
        ),
        pytest.param(
            with_status_phrase(
                TELESCOPE, RETIRED, "{referent} was retired, {referent} gone"
            ),
            (
                TELESCOPE,
                str(RETIRED),
                "{referent} was retired, {referent} gone",
            ),
            id="a-status-phrase-with-two-referent-slots",
        ),
        pytest.param(
            without_mention(CAMERA),
            (CAMERA, "mention template"),
            id="a-type-with-no-mention-template",
        ),
        pytest.param(
            with_mention(TELESCOPE, "the {mountCode} {lensKind} telescope"),
            (TELESCOPE, "the {mountCode} {lensKind} telescope"),
            id="a-mention-template-with-an-extra-slot",
        ),
        pytest.param(
            with_mention(TELESCOPE, "the telescope"),
            (TELESCOPE, "the telescope"),
            id="a-mention-template-missing-an-anchor-slot",
        ),
        pytest.param(
            without_type_noun(TELESCOPE),
            (TELESCOPE, "noun"),
            id="a-type-with-no-noun",
        ),
        pytest.param(
            without_link_phrase(MOUNTED_ON),
            (MOUNTED_ON, "link phrase"),
            id="a-link-with-no-link-phrase",
        ),
        pytest.param(
            without_actor_noun(OBSERVATORY.name),
            (OBSERVATORY.name, "actor noun"),
            id="an-actor-with-no-noun",
        ),
        pytest.param(
            without_source_noun(LOGBOOK),
            (LOGBOOK, "source noun"),
            id="a-document-source-with-no-noun",
        ),
        pytest.param(
            # A speaker is named by its persona, never by a noun.
            with_source_nouns((STARGAZER.id, "stargazer")),
            (STARGAZER.id, "source noun of a speaker"),
            id="a-speaker-source-with-a-noun",
        ),
        pytest.param(
            WITH_A_SILENT_EYEPIECE,
            (TELESCOPE, EYEPIECE, Eyepiece.__name__),
            id="a-relation-whose-class-has-no-render-hint",
        ),
    ],
)
def test_missing_wording_fails_only_its_check(
    pack: Pack, names: tuple[str, ...]
) -> None:
    error = load_error(pack)

    (failure,) = error.failures
    assert error.checks == {Check.WORDING_COMPLETE}
    assert failure.names == names


def test_one_load_reports_every_missing_verb() -> None:
    error = load_error(without_verbs(RETIRE_TELESCOPE, REFOCUS_TELESCOPE))

    named = {failure.names for failure in error.failures}
    assert error.checks == {Check.WORDING_COMPLETE}
    assert named == {(RETIRE_TELESCOPE,), (REFOCUS_TELESCOPE,)}


def test_a_relation_neither_askable_nor_updated_needs_no_noun_phrase() -> None:
    # The mirror size is no longer asked about, and no MUTATE updates it,
    # so its phrase can go.
    pack = replace(
        _with_telescope_relation(
            MIRROR_SIZE,
            replace(TELESCOPE_BLOCK.relations[MIRROR_SIZE], askable=False),
        ),
        wording=without_noun_phrase(TELESCOPE, MIRROR_SIZE).wording,
    )

    load(pack)


def test_an_entry_status_no_move_returns_to_needs_no_phrase() -> None:
    # With no return from repair, only the install reaches observing.
    telescope = replace(
        TELESCOPE_BLOCK,
        status_moves=tuple(
            move
            for move in TELESCOPE_BLOCK.status_moves
            if move.name != RETURN_TELESCOPE
        ),
    )
    verbs = {
        name: verb
        for name, verb in WORDING.verbs.items()
        if name != RETURN_TELESCOPE
    }
    wording = without_status_phrase(TELESCOPE, OBSERVING).wording
    pack = replace(
        with_wording(replace(wording, verbs=verbs)),
        types=(telescope, CAMERA_BLOCK),
    )

    load(pack)


def test_a_day_offset_relation_needs_no_render_hint() -> None:
    # The core says a day offset as a date, so no pack class renders it.
    load(drawing_the_install_day(INSTALL_DAYS))
