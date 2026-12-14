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

# The dialogue twin's intro, word for word as the design doc words it.
INTRO = (
    "The history below is written as one block per conversation, oldest"
    " first, each headed by the conversation's id and date."
)

FILE_NAMES = ["format_note.txt", "intro.txt", "answer_instruction.txt"]


def _folder(tmp_path: Path, **texts: str | None) -> Path:
    """A folder holding every text, filler unless given; None is no file."""

    for name in FILE_NAMES:
        text = texts.get(name, f"Some text for {name}.")
        if text is not None:
            (tmp_path / name).write_text(text, encoding="utf-8")

    return tmp_path


def test_the_committed_format_note_is_written_out_word_for_word() -> None:
    assert load_subject_texts().format_note == FORMAT_NOTE


def test_the_committed_intro_is_written_out_word_for_word() -> None:
    assert load_subject_texts().intro == INTRO


def test_the_committed_answer_instruction_names_no_status() -> None:
    instruction = load_subject_texts().answer_instruction.lower()

    # A status word would tell the Subject which status its task has.
    for word in ["answerable", "conflicting", "absent"]:
        assert word not in instruction


def test_the_committed_answer_instruction_asks_for_one_object_of_two_keys() -> (
    None
):
    instruction = load_subject_texts().answer_instruction

    assert "one JSON object and nothing else" in instruction
    assert "`answer`" in instruction
    assert "`sessions`" in instruction


def test_the_committed_answer_instruction_says_conversation() -> None:
    # "Conversation" is the noun every Subject-facing text uses.
    assert "conversation" in load_subject_texts().answer_instruction


def test_each_text_is_read_from_its_own_file(tmp_path: Path) -> None:
    folder = _folder(
        tmp_path,
        **{
            "format_note.txt": "Read the graph.",
            "intro.txt": "Read the history.",
            "answer_instruction.txt": "Answer in JSON.",
        },
    )

    assert load_subject_texts(folder) == SubjectTexts(
        format_note="Read the graph.",
        intro="Read the history.",
        answer_instruction="Answer in JSON.",
    )


def test_a_text_is_its_file_without_the_space_around_it(tmp_path: Path) -> None:
    folder = _folder(
        tmp_path, **{"intro.txt": "\nRead the blocks:\n  one per line.\n\n"}
    )

    assert (
        load_subject_texts(folder).intro == "Read the blocks:\n  one per line."
    )


@pytest.mark.parametrize("name", FILE_NAMES)
def test_a_missing_file_is_refused_by_name(tmp_path: Path, name: str) -> None:
    with pytest.raises(SubjectTextError) as refused:
        load_subject_texts(_folder(tmp_path, **{name: None}))

    assert str(refused.value) == f"{tmp_path / name}: missing"


@pytest.mark.parametrize("name", FILE_NAMES)
@pytest.mark.parametrize(
    "text", ["", " ", "\n\n\t\n"], ids=["empty", "a_space", "blank_lines"]
)
def test_a_file_with_no_text_is_refused_by_name(
    tmp_path: Path, name: str, text: str
) -> None:
    with pytest.raises(SubjectTextError) as refused:
        load_subject_texts(_folder(tmp_path, **{name: text}))

    assert str(refused.value) == f"{tmp_path / name}: needs some text"
