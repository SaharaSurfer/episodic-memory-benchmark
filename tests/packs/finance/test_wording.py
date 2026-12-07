import pytest

from mbench.packs.finance.dialogue import BANK, CLIENT
from mbench.packs.finance.wording import WORDING
from mbench.packs.finance.world import (
    APPLIES_TO_ACCOUNT,
    HAS_CORRESPONDING_ACCOUNT,
    IS_ABOUT,
    KIND,
    REPLACES,
    TRANSACTION,
)
from mbench.packs.spec import LoadedPack

# Every relation phrase fills "What is …?" and "What was … changed to?", so
# each opens as a noun phrase does, never as a clause ("who … was with").
DETERMINERS = ("the ", "a ", "an ")


@pytest.mark.parametrize(
    ("key", "phrase"),
    [
        pytest.param(key, phrase, id=f"{key[0]}-{key[1]}")
        for key, phrase in WORDING.noun_phrases.items()
    ],
)
def test_no_noun_phrase_is_a_clause(key: tuple[str, str], phrase: str) -> None:
    assert phrase.startswith(DETERMINERS), key


def test_every_link_has_its_link_phrase(loaded: LoadedPack) -> None:
    assert loaded.wording is not None
    assert loaded.wording.link_phrases == {
        IS_ABOUT: "is about",
        HAS_CORRESPONDING_ACCOUNT: "is linked to",
        APPLIES_TO_ACCOUNT: "is on",
        REPLACES: "replaces",
    }


def test_a_transactions_kind_has_its_noun_phrase(loaded: LoadedPack) -> None:
    # Nobody asks a transaction's kind, but a turn may still state it.
    assert loaded.wording is not None
    assert (
        loaded.wording.noun_phrases[TRANSACTION, KIND] == "the type of {holder}"
    )


def test_every_actor_and_document_source_has_its_noun(
    loaded: LoadedPack,
) -> None:
    assert loaded.wording is not None
    assert loaded.wording.actor_nouns == {
        CLIENT.name: "client",
        BANK.name: "bank",
    }
    assert loaded.wording.source_nouns == {
        "app_notification": "app notification",
        "email": "email",
        "letter": "letter",
        "statement": "statement",
    }


def test_the_render_examples_are_the_forms_easy_to_miscopy(
    loaded: LoadedPack,
) -> None:
    assert loaded.wording is not None
    assert loaded.wording.render_examples == (
        "ending 4471",
        "26.40%",
        "$1,234.56",
        "the 15th",
    )
