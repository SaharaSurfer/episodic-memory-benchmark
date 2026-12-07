from dataclasses import replace

import pytest

from mbench.packs.spec import (
    Framing,
    LoadedMutateStep,
    LoadedPack,
    Source,
    SourceKind,
    equally_weighty,
)
from tests.testpack.pack import LOADED_PACK


def _framed(**framings: tuple[Framing, ...]) -> LoadedPack:
    """The test pack with exactly these framings."""

    return replace(LOADED_PACK, framings=framings)


@pytest.mark.parametrize(
    ("framings", "expected"),
    [
        ((), False),
        ((Framing("CLIENT", "customer"),), False),
        ((Framing("BANK", "customer"),), False),
        ((Framing("BANK", "letter"),), True),
        ((Framing("CLIENT", "operator"),), True),
        ((Framing("CLIENT", "customer"), Framing("BANK", "operator")), True),
    ],
    ids=[
        "no framing",
        "owner starts, owner's speaker states",
        "bank starts, owner's speaker states",
        "a document states",
        "owner starts, another speaker states",
        "one framing of two qualifies",
    ],
)
def test_the_owner_rule_needs_a_source_other_than_the_owners_speaker(
    framings: tuple[Framing, ...], expected: bool
) -> None:
    pack = _framed(LOCK_CARD=framings)

    assert pack.passes_owner_rule("LOCK_CARD") is expected


@pytest.mark.parametrize(
    ("action", "framing", "named"),
    [
        ("LOCK_CARDS", Framing("BANK", "letter"), "LOCK_CARDS"),
        ("LOCK_CARD", Framing("BANKER", "letter"), "BANKER"),
        ("LOCK_CARD", Framing("BANK", "lettre"), "lettre"),
    ],
    ids=["action", "initiator", "source"],
)
def test_a_framing_naming_something_the_pack_lacks_is_refused(
    action: str, framing: Framing, named: str
) -> None:
    with pytest.raises(ValueError, match=named):
        _framed(**{action: (framing,)})


def test_the_framings_are_read_only() -> None:
    framings = LOADED_PACK.framings

    with pytest.raises(TypeError, match="item assignment"):
        framings["LOCK_CARD"] = ()  # type: ignore[index]


def test_shared_initiators_are_those_both_actions_offer() -> None:
    pack = _framed(
        LOCK_CARD=(Framing("BANK", "letter"), Framing("CLIENT", "email")),
        CLOSE_CARD=(Framing("BANK", "email"),),
    )

    assert pack.shared_initiators("LOCK_CARD", "CLOSE_CARD") == {"BANK"}


def test_a_framing_the_owners_speaker_states_offers_no_initiator() -> None:
    pack = _framed(
        LOCK_CARD=(Framing("BANK", "customer"), Framing("CLIENT", "email")),
        CLOSE_CARD=(Framing("BANK", "email"),),
    )

    assert pack.shared_initiators("LOCK_CARD", "CLOSE_CARD") == frozenset()


def test_the_contestable_initiators_follow_who_the_speakers_represent() -> None:
    # The operator now speaks for the owner, so what it states is uncontested.
    speakers = {
        **LOADED_PACK.speakers,
        "operator": replace(
            LOADED_PACK.speakers["operator"], represents="CLIENT"
        ),
    }
    pack = replace(LOADED_PACK, speakers=speakers)

    assert LOADED_PACK.contestable_initiators["ISSUE_CARD"] == {
        "BANK",
        "CLIENT",
    }
    assert pack.contestable_initiators["ISSUE_CARD"] == frozenset()


def test_the_writers_of_a_pair_are_its_mutates_in_declaration_order() -> None:
    writers = LOADED_PACK.writers("PAYMENT_CARD", "hasStatus")

    assert [action.name for action in writers] == [
        "ACTIVATE_CARD",
        "LOCK_CARD",
        "UNLOCK_CARD",
        "CLOSE_CARD",
    ]


def test_the_injectable_writers_leave_out_the_disabled_mutates() -> None:
    pack = replace(LOADED_PACK, disabled_mutates=("LOCK_CARD",))

    injectable = pack.writers("PAYMENT_CARD", "hasStatus", injectable=True)

    assert [action.name for action in injectable] == [
        "ACTIVATE_CARD",
        "UNLOCK_CARD",
        "CLOSE_CARD",
    ]
    assert len(pack.writers("PAYMENT_CARD", "hasStatus")) == 4


def test_a_pair_no_mutate_writes_has_no_writers() -> None:
    assert LOADED_PACK.writers("PAYMENT_CARD", "isAbout") == ()


@pytest.mark.parametrize(
    ("source", "framing"),
    [
        (None, Framing("CLIENT", "customer")),
        ("letter", Framing("CLIENT", "letter")),
    ],
    ids=["the initiator's default source", "the source named"],
)
def test_a_steps_framing_is_its_initiator_and_the_source_stating_it(
    source: str | None, framing: Framing
) -> None:
    step = LoadedMutateStep("LOCK_CARD", "CLIENT", "card", source=source)

    assert LOADED_PACK.framing(step) == framing


def test_equally_weighty_sources_share_an_authority_in_declared_order() -> None:
    sources = [
        Source("a", SourceKind.DOCUMENT, authority=1),
        Source("b", SourceKind.DOCUMENT, authority=2),
        Source("c", SourceKind.DOCUMENT, authority=1),
    ]

    # One document twice is two messages, so it pairs with itself.
    assert equally_weighty(sources) == (
        ("a", "a"),
        ("a", "c"),
        ("b", "b"),
        ("c", "a"),
        ("c", "c"),
    )


def test_a_speaker_is_not_equally_weighty_with_itself() -> None:
    sources = [
        Source("x", SourceKind.SPEAKER, authority=1),
        Source("y", SourceKind.SPEAKER, authority=1),
        Source("d", SourceKind.DOCUMENT, authority=1),
    ]

    # One speaker giving two figures reads as a self-correction; two
    # speakers, or a speaker and a document, still pair.
    assert equally_weighty(sources) == (
        ("x", "y"),
        ("x", "d"),
        ("y", "x"),
        ("y", "d"),
        ("d", "x"),
        ("d", "y"),
        ("d", "d"),
    )
