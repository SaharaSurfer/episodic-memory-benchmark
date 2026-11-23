from dataclasses import replace
from pathlib import Path

import pytest

from mbench.packs.checks import Check
from mbench.packs.declared import Pack
from tests.packs.base.errors import load_error
from tests.packs.base.pack import BASE_PACK, STARGAZER

VALID_LINE = '{"name": "Vela Quist", "text": "Keeps a notebook."}'
# The names a failure of the base speaker's persona file starts with.
FILE_NAMES = (STARGAZER.id, str(STARGAZER.personas))


def _pack_with_personas(folder: Path, *lines: str) -> Pack:
    """The base pack in this folder, its speaker's persona file these lines."""

    path = folder / STARGAZER.personas
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")

    return replace(BASE_PACK, folder=folder)


def test_a_missing_persona_file_stops_the_load(tmp_path: Path) -> None:
    error = load_error(replace(BASE_PACK, folder=tmp_path))

    assert error.checks == {Check.PERSONA_FILE}
    assert [failure.names for failure in error.failures] == [FILE_NAMES]


def test_a_persona_file_not_in_utf8_stops_the_load(tmp_path: Path) -> None:
    pack = _pack_with_personas(tmp_path)
    (tmp_path / STARGAZER.personas).write_bytes(b"\xff")

    error = load_error(pack)

    assert error.checks == {Check.PERSONA_FILE}
    assert [failure.names for failure in error.failures] == [FILE_NAMES]


@pytest.mark.parametrize(
    "line",
    [
        pytest.param("not json at all", id="not JSON"),
        pytest.param('["Vela Quist", "a text"]', id="not an object"),
        pytest.param('{"name": "Vela Quist"}', id="missing text"),
        pytest.param(
            '{"name": "Vela Quist", "text": "a text", "age": "40"}',
            id="extra field",
        ),
        pytest.param('{"name": 7, "text": "a text"}', id="name not a string"),
        pytest.param("", id="blank line"),
    ],
)
def test_a_malformed_persona_line_stops_the_load(
    tmp_path: Path, line: str
) -> None:
    pack = _pack_with_personas(tmp_path, VALID_LINE, line)

    error = load_error(pack)

    assert error.checks == {Check.PERSONA_FILE}
    assert [failure.names for failure in error.failures] == [
        (*FILE_NAMES, "line 2")
    ]


def test_every_malformed_persona_line_is_reported(tmp_path: Path) -> None:
    pack = _pack_with_personas(
        tmp_path, "not json", VALID_LINE, '{"text": "a text"}'
    )

    error = load_error(pack)

    assert [failure.names[-1] for failure in error.failures] == [
        "line 1",
        "line 3",
    ]


def test_a_bad_persona_file_is_reported_with_the_dangling_names(
    tmp_path: Path,
) -> None:
    dangling_owner = replace(BASE_PACK.dialogue, owner="COMET")
    pack = replace(BASE_PACK, folder=tmp_path, dialogue=dangling_owner)

    error = load_error(pack)

    assert error.checks == {Check.UNDECLARED_NAME, Check.PERSONA_FILE}
