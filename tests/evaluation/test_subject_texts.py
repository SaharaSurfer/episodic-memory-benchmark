from pathlib import Path

import pytest

from mbench.evaluation.subject_texts import (
    SubjectTextError,
    SubjectTexts,
    load_subject_texts,
)

# The graph twin's format note, word for word as the design doc words it.
FORMAT_NOTE = (
    "The memory below is a graph, written as one block per conversation,"
    " oldest first. Each block is a JSON object: the conversation's `id` and"
    " `date`, and the `edges` that conversation added. Each edge is"
    ' `{"source": …, "relation": …, "target": …}`. A node is written in full'
    ' wherever it appears: an entity as `{"type", "id"}`, a value as'
    ' `{"id", "value"}`, a conversation as `{"id", "date"}`. A value node is'
    " one value as stated in the conversation that added it; a value stated"
    " later for the same entity and relation is a new node. The relation"
    " `saidIn` means a value was stated again, unchanged, in that"
    " conversation. Entity and value ids are internal labels: conversations"
    " and questions name an entity by its values. Two values added for the"
    " same entity and relation in one conversation were both stated there,"
    " and neither replaces the other."
)


def _folder(tmp_path: Path, format_note: str | None) -> Path:
    # A text given as None has no file.
    if format_note is not None:
        (tmp_path / "format_note.txt").write_text(format_note, encoding="utf-8")

    return tmp_path


def test_the_committed_format_note_is_written_out_word_for_word() -> None:
    assert load_subject_texts() == SubjectTexts(format_note=FORMAT_NOTE)


def test_a_text_is_its_file_without_the_space_around_it(tmp_path: Path) -> None:
    folder = _folder(tmp_path, "\nRead the blocks:\n  one per line.\n\n")

    assert load_subject_texts(folder).format_note == (
        "Read the blocks:\n  one per line."
    )


def test_a_missing_file_is_refused_by_name(tmp_path: Path) -> None:
    with pytest.raises(SubjectTextError) as refused:
        load_subject_texts(_folder(tmp_path, None))

    assert str(refused.value) == f"{tmp_path / 'format_note.txt'}: missing"


@pytest.mark.parametrize(
    "note", ["", " ", "\n\n\t\n"], ids=["empty", "a_space", "blank_lines"]
)
def test_a_file_with_no_text_is_refused_by_name(
    tmp_path: Path, note: str
) -> None:
    with pytest.raises(SubjectTextError) as refused:
        load_subject_texts(_folder(tmp_path, note))

    assert str(refused.value) == (
        f"{tmp_path / 'format_note.txt'}: needs some text"
    )
