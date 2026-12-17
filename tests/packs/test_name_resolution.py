from collections.abc import Mapping
from dataclasses import replace

import pytest

from mbench.core.values.samplers import Choice
from mbench.packs.checks.rules import Check, PackLoadError
from mbench.packs.declared import (
    Dialogue,
    Fixed,
    Pack,
    Provenance,
    Rel,
    TypeBlock,
)
from mbench.packs.loader import load
from mbench.packs.spec import ByType, Copy, CopyLink, Direction, Gate
from tests.packs.base.errors import load_error
from tests.packs.base.pack import (
    ATTACH_GATE,
    BASE_PACK,
    CAMERA_BLOCK,
    CONDITION,
    INSTALL_TELESCOPE,
    LENS_KIND,
    MAGNIFICATION,
    MOUNT_CODE,
    MOUNTED_ON,
    OPTICS,
    REPAIR_TELESCOPE,
    STARGAZER,
    TELESCOPE,
    TELESCOPE_BLOCK,
    WORDING,
)
from tests.packs.base.samplers import with_init_sampler
from tests.packs.base.values import OBSERVING, REFRACTOR, Condition, LensKind
from tests.packs.base.wording import (
    with_actor_nouns,
    with_hops,
    with_init_phrase,
    with_link_phrases,
    with_mention,
    with_noun_phrases,
    with_source_nouns,
    with_status_phrase,
    with_type_noun,
    with_verb,
    with_wording,
)

EYEPIECE = "eyepiece"
RESTS_ON = "restsOn"
HOUSED_IN = "housedIn"
TRIPOD = "TRIPOD"
PIER = "PIER"
COMET = "COMET"
TELEGRAM = "telegram"
INSTALL_REFLECTOR = "INSTALL_REFLECTOR"
STATE = "state"
(INSTALL,) = TELESCOPE_BLOCK.inits
(ATTACH,) = CAMERA_BLOCK.inits


def _with_types(telescope: TypeBlock, camera: TypeBlock) -> Pack:
    """The base pack with these two blocks in place of its own."""

    return replace(BASE_PACK, types=(telescope, camera))


def _with_telescope_provenance(provenance: Mapping[str, Provenance]) -> Pack:
    """The base pack whose telescope INIT adds these provenances."""

    init = replace(INSTALL, provenance={**INSTALL.provenance, **provenance})

    return _with_types(replace(TELESCOPE_BLOCK, inits=(init,)), CAMERA_BLOCK)


def _with_camera(
    provenance: Mapping[str, Provenance] | None = None,
    links: Mapping[str, frozenset[str]] | None = None,
    command_links: Mapping[str, Gate] | None = None,
) -> Pack:
    """The base pack whose camera block and INIT change as given."""

    init = replace(
        ATTACH,
        provenance=ATTACH.provenance if provenance is None else provenance,
        links=ATTACH.links if command_links is None else command_links,
    )
    camera = replace(
        CAMERA_BLOCK,
        links=CAMERA_BLOCK.links if links is None else links,
        inits=(init,),
    )

    return _with_types(TELESCOPE_BLOCK, camera)


def _with_samplers(
    init_key: tuple[str, str] | None = None,
    step_key: tuple[str, str] | None = None,
) -> Pack:
    """The base pack with one more first-value or step sampler key."""

    values = BASE_PACK.values
    sampler = values.step_samplers[(TELESCOPE, MAGNIFICATION)]
    init_samplers = dict(values.init_samplers)
    step_samplers = dict(values.step_samplers)

    if init_key is not None:
        init_samplers[init_key] = sampler
    if step_key is not None:
        step_samplers[step_key] = sampler

    return replace(
        BASE_PACK,
        values=replace(
            values, init_samplers=init_samplers, step_samplers=step_samplers
        ),
    )


def _with_copied_link(copy: CopyLink) -> Pack:
    """The base pack whose camera has a second link, set by this copy."""

    return _with_camera(
        links={**CAMERA_BLOCK.links, HOUSED_IN: frozenset({TELESCOPE})},
        provenance={**ATTACH.provenance, HOUSED_IN: copy},
    )


def _with_dialogue(dialogue: Dialogue) -> Pack:
    """The base pack with this dialogue block."""

    return replace(BASE_PACK, dialogue=dialogue)


def _with_telescope(block: TypeBlock) -> Pack:
    """The base pack with this block in place of its telescope."""

    return _with_types(block, CAMERA_BLOCK)


# A second type a camera can sit on: it meets the camera's endpoint gate
# but has no lens kind to copy.
PIER_BLOCK = TypeBlock(PIER, relations={CONDITION: Rel(Condition)})
ON_TELESCOPE_OR_PIER = {MOUNTED_ON: frozenset({TELESCOPE, PIER})}


def _with_pier() -> Pack:
    """The base pack whose camera may also sit on a pier."""

    camera = replace(CAMERA_BLOCK, links=ON_TELESCOPE_OR_PIER)

    return replace(BASE_PACK, types=(TELESCOPE_BLOCK, camera, PIER_BLOCK))


# A gate on a relation the telescope never declares.
EYEPIECE_GATE = {EYEPIECE: frozenset({REFRACTOR})}


# Per kind of dangling name, a pack holding one, and names its failure
# must hold: the dangling one, and any that tell it from a lookalike.
DANGLING = [
    pytest.param(
        _with_telescope_provenance({EYEPIECE: Fixed(REFRACTOR)}),
        (EYEPIECE,),
        id="provenance-of-an-undeclared-relation",
    ),
    pytest.param(
        # The telescope has the link, so only the camera's own key dangles.
        _with_types(
            replace(TELESCOPE_BLOCK, links={HOUSED_IN: frozenset({TELESCOPE})}),
            replace(
                CAMERA_BLOCK,
                inits=(
                    replace(
                        ATTACH,
                        provenance={
                            **ATTACH.provenance,
                            HOUSED_IN: CopyLink(MOUNTED_ON, HOUSED_IN),
                        },
                    ),
                ),
            ),
        ),
        (HOUSED_IN,),
        id="provenance-of-an-undeclared-link",
    ),
    pytest.param(
        _with_samplers(init_key=(INSTALL_REFLECTOR, MOUNT_CODE)),
        (INSTALL_REFLECTOR,),
        id="first-value-sampler-of-an-undeclared-init",
    ),
    pytest.param(
        _with_samplers(init_key=(INSTALL_TELESCOPE, EYEPIECE)),
        (EYEPIECE,),
        id="first-value-sampler-of-an-undeclared-relation",
    ),
    pytest.param(
        _with_samplers(step_key=(TRIPOD, MAGNIFICATION)),
        (TRIPOD,),
        id="step-sampler-of-an-undeclared-type",
    ),
    pytest.param(
        _with_samplers(step_key=(TELESCOPE, EYEPIECE)),
        (EYEPIECE,),
        id="step-sampler-of-an-undeclared-relation",
    ),
    pytest.param(
        _with_camera(provenance={OPTICS: Copy(RESTS_ON, LENS_KIND)}),
        (RESTS_ON,),
        id="copy-via-an-undeclared-link",
    ),
    pytest.param(
        _with_camera(provenance={OPTICS: Copy(MOUNTED_ON, EYEPIECE)}),
        (EYEPIECE,),
        id="copy-of-a-relation-the-linked-type-lacks",
    ),
    pytest.param(
        _with_copied_link(CopyLink(RESTS_ON, HOUSED_IN)),
        (RESTS_ON,),
        id="copied-link-via-an-undeclared-link",
    ),
    pytest.param(
        # The camera declares the link, so the failure must name the
        # telescope, which lacks it.
        _with_copied_link(CopyLink(MOUNTED_ON, HOUSED_IN)),
        (TELESCOPE, HOUSED_IN),
        id="copied-link-the-linked-type-lacks",
    ),
    pytest.param(
        _with_camera(command_links={MOUNTED_ON: ATTACH_GATE, RESTS_ON: {}}),
        (RESTS_ON,),
        id="command-naming-an-undeclared-link",
    ),
    pytest.param(
        _with_pier(),
        (PIER, LENS_KIND),
        id="copy-of-a-relation-one-of-the-linked-types-lacks",
    ),
    pytest.param(
        # The camera's copy and endpoint gate read through this link too, so
        # an undeclared target must be skipped there, not looked up.
        _with_camera(links={MOUNTED_ON: frozenset({TELESCOPE, TRIPOD})}),
        (TRIPOD,),
        id="link-to-an-undeclared-type",
    ),
    pytest.param(
        _with_camera(
            provenance={OPTICS: ByType(MOUNTED_ON, {TRIPOD: REFRACTOR})}
        ),
        (TRIPOD,),
        id="bytype-keyed-by-an-undeclared-type",
    ),
    pytest.param(
        _with_camera(
            provenance={OPTICS: ByType(RESTS_ON, {TELESCOPE: REFRACTOR})}
        ),
        (RESTS_ON,),
        id="bytype-via-an-undeclared-link",
    ),
    pytest.param(
        _with_telescope(
            replace(
                TELESCOPE_BLOCK,
                relations={
                    **TELESCOPE_BLOCK.relations,
                    MAGNIFICATION: replace(
                        TELESCOPE_BLOCK.relations[MAGNIFICATION],
                        gate=EYEPIECE_GATE,
                    ),
                },
            )
        ),
        (EYEPIECE,),
        id="mutate-gate-on-an-undeclared-relation",
    ),
    pytest.param(
        _with_telescope(
            replace(
                TELESCOPE_BLOCK,
                status_moves=tuple(
                    replace(move, gate=EYEPIECE_GATE)
                    if move.name == REPAIR_TELESCOPE
                    else move
                    for move in TELESCOPE_BLOCK.status_moves
                ),
            )
        ),
        (EYEPIECE,),
        id="move-gate-on-an-undeclared-relation",
    ),
    pytest.param(
        _with_camera(
            command_links={MOUNTED_ON: {EYEPIECE: frozenset({OBSERVING})}}
        ),
        (EYEPIECE,),
        id="endpoint-gate-on-a-relation-the-linked-type-lacks",
    ),
    pytest.param(
        _with_telescope(replace(TELESCOPE_BLOCK, status=STATE)),
        (STATE,),
        id="status-of-an-undeclared-relation",
    ),
    pytest.param(
        _with_telescope(replace(TELESCOPE_BLOCK, own_date=EYEPIECE)),
        (TELESCOPE, EYEPIECE),
        id="own-date-of-an-undeclared-relation",
    ),
    pytest.param(
        _with_telescope(
            replace(TELESCOPE_BLOCK, anchor=(MOUNT_CODE, EYEPIECE))
        ),
        (TELESCOPE, EYEPIECE),
        id="anchor-part-of-an-undeclared-relation",
    ),
    pytest.param(
        _with_dialogue(
            replace(
                BASE_PACK.dialogue,
                speakers=(replace(STARGAZER, represents=COMET),),
            )
        ),
        (COMET,),
        id="speaker-of-an-undeclared-actor",
    ),
    pytest.param(
        _with_dialogue(replace(BASE_PACK.dialogue, owner=COMET)),
        (COMET,),
        id="undeclared-owner",
    ),
    pytest.param(
        with_verb(INSTALL_REFLECTOR, "installed {referent}"),
        (INSTALL_REFLECTOR,),
        id="verb-for-an-undeclared-action-type",
    ),
    pytest.param(
        with_noun_phrases((TRIPOD, CONDITION, "the condition of {holder}")),
        (TRIPOD,),
        id="noun-phrase-for-an-undeclared-type",
    ),
    pytest.param(
        with_noun_phrases((TELESCOPE, EYEPIECE, "the eyepiece of {holder}")),
        (TELESCOPE, EYEPIECE),
        id="noun-phrase-for-a-relation-the-type-lacks",
    ),
    pytest.param(
        with_hops((RESTS_ON, Direction.BACKWARD, "what rests on {mention}")),
        (RESTS_ON,),
        id="hop-override-for-an-undeclared-link",
    ),
    pytest.param(
        with_link_phrases((RESTS_ON, "rests on")),
        (RESTS_ON,),
        id="link-phrase-for-an-undeclared-link",
    ),
    pytest.param(
        with_actor_nouns((COMET, "comet")),
        (COMET,),
        id="actor-noun-for-an-undeclared-actor",
    ),
    pytest.param(
        with_source_nouns((TELEGRAM, "telegram")),
        (TELEGRAM,),
        id="source-noun-for-an-undeclared-source",
    ),
    pytest.param(
        with_init_phrase(TRIPOD, "{referent} was set up"),
        (TRIPOD,),
        id="init-phrase-for-an-undeclared-type",
    ),
    pytest.param(
        with_status_phrase(TRIPOD, OBSERVING, "{referent} was in use"),
        (TRIPOD,),
        id="status-phrase-for-an-undeclared-type",
    ),
    pytest.param(
        with_mention(TRIPOD, "the tripod"),
        (TRIPOD,),
        id="mention-template-for-an-undeclared-type",
    ),
    pytest.param(
        with_type_noun(TRIPOD, "tripod"),
        (TRIPOD,),
        id="noun-for-an-undeclared-type",
    ),
]


@pytest.mark.parametrize(("pack", "names"), DANGLING)
def test_a_dangling_name_fails_only_name_resolution_and_is_named(
    pack: Pack, names: tuple[str, ...]
) -> None:
    error = load_error(pack)

    (failure,) = error.failures
    assert error.checks == {Check.UNDECLARED_NAME}
    assert set(names) <= set(failure.names)


# Two dangling names, one in the values block and one in the dialogue.
TWO_DANGLING = replace(
    _with_samplers(step_key=(TRIPOD, MAGNIFICATION)),
    dialogue=replace(BASE_PACK.dialogue, owner=COMET),
)


def test_one_load_reports_every_dangling_name() -> None:
    error = load_error(TWO_DANGLING)

    named = {name for failure in error.failures for name in failure.names}
    assert {TRIPOD, COMET} <= named
    assert len(error.failures) == 2


def test_the_message_names_the_check_and_every_dangling_name() -> None:
    message = str(load_error(TWO_DANGLING))

    assert Check.UNDECLARED_NAME.name in message
    assert TRIPOD in message
    assert COMET in message


def test_the_message_lists_one_failure_per_line_under_its_heading() -> None:
    # No "pack" in front: whoever knows the pack's name puts it there.
    error = load_error(TWO_DANGLING)

    assert str(error).splitlines() == [
        "fails its load checks:",
        *(f"- {failure}" for failure in error.failures),
    ]


def test_dangling_noun_phrase_keys_are_reported_in_order() -> None:
    # Declared out of order, so only sorting puts the telescope first.
    pack = with_noun_phrases(
        (TRIPOD, CONDITION, "the condition of {holder}"),
        (TELESCOPE, EYEPIECE, "the eyepiece of {holder}"),
    )

    error = load_error(pack)

    assert [failure.names for failure in error.failures] == [
        (TELESCOPE, EYEPIECE),
        (TRIPOD, CONDITION),
    ]


def test_an_undeclared_link_worded_both_ways_dangles_once() -> None:
    pack = with_hops(
        (RESTS_ON, Direction.FORWARD, "what {mention} rests on"),
        (RESTS_ON, Direction.BACKWARD, "what rests on {mention}"),
    )

    error = load_error(pack)

    (failure,) = error.failures
    assert failure.names == (RESTS_ON,)


def test_an_undeclared_type_both_mentioned_and_nouned_dangles_once() -> None:
    pack = with_wording(
        replace(
            WORDING,
            mentions={**WORDING.mentions, TRIPOD: "the tripod"},
            type_nouns={**WORDING.type_nouns, TRIPOD: "tripod"},
        )
    )

    error = load_error(pack)

    (failure,) = error.failures
    assert failure.names == (TRIPOD,)


def test_an_unzoned_anchor_raises_its_guards_error_not_a_load_error() -> None:
    unzoned = replace(
        TELESCOPE_BLOCK,
        relations={**TELESCOPE_BLOCK.relations, MOUNT_CODE: Rel(LensKind)},
    )

    # Drawn as lens kinds, so the values are of the anchor's class.
    pack = with_init_sampler(
        INSTALL_TELESCOPE,
        MOUNT_CODE,
        Choice((REFRACTOR,)),
        _with_types(unzoned, CAMERA_BLOCK),
    )

    with pytest.raises(ValueError, match="no zones") as raised:
        load(pack)

    assert not isinstance(raised.value, PackLoadError)
