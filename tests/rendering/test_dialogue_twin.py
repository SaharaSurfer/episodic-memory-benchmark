import datetime
import json

import pytest

from mbench.core.records.log import SessionRow
from mbench.rendering.dialogue_twin import (
    dialogue_lines,
    fits_a_line,
    session_header,
)


def test_a_sessions_header_is_its_label_and_said_date() -> None:
    row = SessionRow(3, date=datetime.date(2022, 8, 4))

    assert session_header(row) == "S-03 · 4 August 2022"


def test_a_session_with_no_date_has_no_header() -> None:
    with pytest.raises(ValueError, match="session 3 has no date"):
        session_header(SessionRow(3))


def test_each_line_is_a_json_string_of_header_and_turns_in_index_order() -> (
    None
):
    sessions = {
        1: SessionRow(1, date=datetime.date(2022, 8, 9)),
        0: SessionRow(0, date=datetime.date(2022, 8, 4)),
    }

    lines = dialogue_lines(sessions, ("A: hé\nB: yes", "A: later"))

    assert lines == (
        '"S-00 · 4 August 2022\\nA: hé\\nB: yes"\n',
        '"S-01 · 9 August 2022\\nA: later"\n',
    )
    assert [json.loads(line) for line in lines] == [
        "S-00 · 4 August 2022\nA: hé\nB: yes",
        "S-01 · 9 August 2022\nA: later",
    ]


def test_turns_for_another_number_of_sessions_are_refused() -> None:
    sessions = {0: SessionRow(0, date=datetime.date(2022, 8, 4))}

    with pytest.raises(ValueError, match="2 sessions rendered for a log of 1"):
        dialogue_lines(sessions, ("A: one", "A: two"))


def test_a_text_of_one_line_fits_a_line() -> None:
    assert fits_a_line("Fine, the rent went up.", ("A", "B"))


@pytest.mark.parametrize("boundary", ["\n", "\r", "\u2028"])
def test_a_text_with_a_line_boundary_inside_does_not_fit_a_line(
    boundary: str,
) -> None:
    assert not fits_a_line(f"Fine{boundary}the rent went up.", ("A", "B"))


@pytest.mark.parametrize(
    "text", ["A: hello", "B: hello", "A  : hello", "B   :hello"]
)
def test_a_text_opening_with_a_speaker_and_a_colon_does_not_fit_a_line(
    text: str,
) -> None:
    assert not fits_a_line(text, ("A", "B"))


def test_a_speaker_id_after_the_start_fits_a_line() -> None:
    assert fits_a_line("Ask B: she knows.", ("A", "B"))
