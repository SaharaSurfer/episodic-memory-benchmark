from dataclasses import replace

import pytest

from mbench.packs.checks.rules import Check
from tests.packs.base.errors import load_error
from tests.packs.base.pack import BASE_PACK


def test_a_conversation_started_by_no_declared_speaker_is_refused() -> None:
    dialogue = replace(BASE_PACK.dialogue, started_by="comet")

    error = load_error(replace(BASE_PACK, dialogue=dialogue))

    assert error.checks == {Check.OCCASION_STATED}
    assert [failure.names for failure in error.failures] == [
        ("started_by", "comet")
    ]


@pytest.mark.parametrize(
    "occasion",
    [pytest.param("", id="empty"), pytest.param(" \t\n", id="blank")],
)
def test_an_empty_or_blank_occasion_is_refused(occasion: str) -> None:
    dialogue = replace(BASE_PACK.dialogue, occasion=occasion)

    error = load_error(replace(BASE_PACK, dialogue=dialogue))

    assert error.checks == {Check.OCCASION_STATED}
    assert [failure.names for failure in error.failures] == [("occasion",)]
