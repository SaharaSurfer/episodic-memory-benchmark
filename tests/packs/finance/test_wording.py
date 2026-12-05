import pytest

from mbench.packs.finance.wording import WORDING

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
