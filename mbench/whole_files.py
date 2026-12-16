import os
from collections.abc import Iterable
from pathlib import Path

# A file is written under its name with this suffix and then renamed, so a
# file under its own name is whole.
_TEMPORARY = ".tmp"


def write_whole(path: Path, text: str) -> None:
    """Write the text to the path, which never holds only part of it."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + _TEMPORARY)
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def remove_temporary(root: Path, patterns: Iterable[str]) -> None:
    """Remove what a stopped write left under a pattern's temporary names."""

    # Only the names given, so a file of the user's that happens to share
    # the suffix stays; once each, as two patterns may match one name.
    leftovers = {
        path
        for pattern in patterns
        for path in root.glob(pattern + _TEMPORARY)
        if path.is_file()
    }
    for path in leftovers:
        path.unlink()
