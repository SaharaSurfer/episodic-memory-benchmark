import pytest

from mbench.session_texts import SessionTexts

# Given out of index order, and each text ends as it was held: one with its
# newline, one without, one spanning lines.
THREE = SessionTexts({3: "third\n", 1: "first", 2: "second\nmore\n"})


def test_every_sessions_text_is_in_index_order_exactly_as_held() -> None:
    assert THREE.texts == ("first", "second\nmore\n", "third\n")


@pytest.mark.parametrize(
    ("chosen", "texts"),
    [
        pytest.param([3, 1], ("first", "third\n"), id="some, out of order"),
        pytest.param([2], ("second\nmore\n",), id="one"),
        pytest.param([2, 2], ("second\nmore\n",), id="one, twice"),
        pytest.param([], (), id="none"),
        pytest.param(
            [1, 2, 3], ("first", "second\nmore\n", "third\n"), id="every"
        ),
    ],
)
def test_the_texts_for_chosen_sessions_are_in_index_order_exactly_as_held(
    chosen: list[int], texts: tuple[str, ...]
) -> None:
    assert THREE.texts_for(chosen) == texts


def test_the_texts_for_sessions_it_lacks_are_refused_naming_them() -> None:
    with pytest.raises(ValueError, match=r"sessions \[0, 4\] are not held"):
        THREE.texts_for([4, 2, 0])


def test_a_change_to_the_given_texts_does_not_reach_the_value() -> None:
    given = {1: "first"}
    texts = SessionTexts(given)

    given[2] = "second"

    assert texts.texts == ("first",)


def test_texts_given_in_any_order_are_one_value() -> None:
    assert SessionTexts({2: "second", 1: "first"}) == SessionTexts(
        {1: "first", 2: "second"}
    )
