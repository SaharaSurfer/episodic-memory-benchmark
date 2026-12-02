from pathlib import Path


def files(directory: Path) -> dict[str, bytes]:
    """Every file under the directory by its relative path, with its bytes."""

    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }
