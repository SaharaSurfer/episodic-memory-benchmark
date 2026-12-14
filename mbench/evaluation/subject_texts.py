from dataclasses import dataclass
from pathlib import Path

# The text files sit beside the code that puts them in a Subject's context.
TEXT_FOLDER = Path(__file__).parent


class SubjectTextError(ValueError):
    """A text file no run can start from; its text names the file."""


@dataclass(frozen=True)
class SubjectTexts:
    """The fixed texts a Subject's context holds besides the task's own."""

    # Put before the graph twin's first block: how to read the blocks.
    format_note: str

    # Put before the dialogue twin's first block: how the blocks are laid out.
    intro: str

    # Put after the question under every condition: the answer's form.
    answer_instruction: str


def load_subject_texts(folder: Path = TEXT_FOLDER) -> SubjectTexts:
    """The Subject-facing texts of a folder, each checked to say something."""

    return SubjectTexts(
        format_note=_text(folder / "format_note.txt"),
        intro=_text(folder / "intro.txt"),
        answer_instruction=_text(folder / "answer_instruction.txt"),
    )


def _text(path: Path) -> str:
    """The file's text without the space around it, refused when blank."""

    try:
        text = path.read_text(encoding="utf-8").strip()
    except FileNotFoundError as error:
        raise SubjectTextError(f"{path}: missing") from error

    # A blank text would send a Subject a context without that text.
    if not text:
        raise SubjectTextError(f"{path}: needs some text")

    return text
