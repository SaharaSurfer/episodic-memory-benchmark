import pytest

from mbench.packs.spec import Wording


def _wording(verbs: dict[str, str]) -> Wording:
    """A wording with these verbs and no other phrases."""

    return Wording(
        verbs=verbs,
        noun_phrases={},
        mentions={},
        type_nouns={},
        init_phrases={},
        status_phrases={},
        link_phrases={},
        actor_nouns={},
        source_nouns={},
        render_examples=(),
    )


def test_wording_refuses_a_new_phrase() -> None:
    wording = _wording({"open": "opened {referent}"})

    with pytest.raises(TypeError, match="item assignment"):
        wording.verbs["close"] = "closed {referent}"  # type: ignore[index]


def test_the_callers_dict_changed_later_does_not_reach_the_wording() -> None:
    verbs = {"open": "opened {referent}"}
    wording = _wording(verbs)

    verbs["open"] = "closed {referent}"

    assert wording.verbs == {"open": "opened {referent}"}
