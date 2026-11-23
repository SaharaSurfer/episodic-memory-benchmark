from dataclasses import replace

import pytest

from mbench.packs.checks import Check
from mbench.packs.declared import Pack
from mbench.packs.loader import load
from tests.packs.base.errors import load_error
from tests.packs.base.pack import (
    CAMERA_BLOCK,
    INSTALL_TELESCOPE,
    MAGNIFICATION,
    OBSERVATORY,
    REFOCUS_TELESCOPE,
    RETIRE_TELESCOPE,
    TELESCOPE,
    TELESCOPE_BLOCK,
)
from tests.packs.base.wording import (
    with_verb,
    without_actor_noun,
    without_noun_phrase,
    without_verbs,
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
