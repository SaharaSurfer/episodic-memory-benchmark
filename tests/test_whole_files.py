from pathlib import Path

from mbench.whole_files import remove_temporary, write_whole
from tests.directory import files


def test_a_whole_write_leaves_the_text_and_no_temporary_file(
    tmp_path: Path,
) -> None:
    path = tmp_path / "deep" / "er" / "file.json"
    write_whole(path, "a much longer first text\n")

    write_whole(path, "second\n")

    assert files(tmp_path) == {"deep/er/file.json": b"second\n"}


def test_only_the_temporary_names_of_the_patterns_are_removed(
    tmp_path: Path,
) -> None:
    for name in (
        "top.json.tmp",
        "a/1.jsonl.tmp",
        "a/2.jsonl.tmp",
        # Not a temporary name of a pattern's, so each stays.
        "top.json",
        "notes.tmp",
        "a/1.json.tmp",
    ):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("left")
    # A directory under a temporary name is no stopped write, so it stays.
    (tmp_path / "a/3.jsonl.tmp").mkdir()

    # The last two patterns both match a/1.jsonl.tmp, which goes once.
    remove_temporary(tmp_path, ("top.json", "a/*.jsonl", "*/1.jsonl"))

    assert sorted(files(tmp_path)) == ["a/1.json.tmp", "notes.tmp", "top.json"]
    assert (tmp_path / "a/3.jsonl.tmp").is_dir()
