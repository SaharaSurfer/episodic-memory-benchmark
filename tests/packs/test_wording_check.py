from dataclasses import dataclass, replace
from typing import ClassVar

import pytest

from mbench.core.values.protocol import ValueClass
from mbench.core.values.samplers import Choice
from mbench.packs.checks.rules import Check
from mbench.packs.declared import Pack, Rel
from mbench.packs.loader import load
from tests.packs.base.errors import load_error
from tests.packs.base.pack import (
    CAMERA,
    CAMERA_BLOCK,
    INSTALL_TELESCOPE,
    MAGNIFICATION,
    OBSERVATORY,
    REFOCUS_TELESCOPE,
    RETIRE_TELESCOPE,
    TELESCOPE,
    TELESCOPE_BLOCK,
)
from tests.packs.base.samplers import (
    INSTALL_DAYS,
    drawing_a_telescope_relation,
    drawing_the_install_day,
)
from tests.packs.base.wording import (
    with_mention,
    with_verb,
    without_actor_noun,
    without_mention,
    without_noun_phrase,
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
            without_actor_noun(OBSERVATORY.name),
            (OBSERVATORY.name,),
            id="an-actor-with-no-noun",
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


def test_a_relation_that_is_not_askable_needs_no_noun_phrase() -> None:
    # The magnification is no longer asked about, so its phrase can go.
    magnification = replace(
        TELESCOPE_BLOCK.relations[MAGNIFICATION], askable=False
    )
    telescope = replace(
        TELESCOPE_BLOCK,
        relations={**TELESCOPE_BLOCK.relations, MAGNIFICATION: magnification},
    )
    pack = replace(
        without_noun_phrase(TELESCOPE, MAGNIFICATION),
        types=(telescope, CAMERA_BLOCK),
    )

    load(pack)


def test_a_day_offset_relation_needs_no_render_hint() -> None:
    # The core says a day offset as a date, so no pack class renders it.
    load(drawing_the_install_day(INSTALL_DAYS))
