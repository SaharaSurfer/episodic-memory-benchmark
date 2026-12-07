from pathlib import Path


def files(directory: Path) -> dict[str, bytes]:
    """Every file under the directory by its relative path, with its bytes."""

    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def write_files(directory: Path, held: dict[str, bytes]) -> None:
    """Write each named file under the directory with its bytes."""

    for name, data in held.items():
        (directory / name).parent.mkdir(parents=True, exist_ok=True)
        (directory / name).write_bytes(data)


def holding(directory: Path, name: str) -> None:
    """Put the named file, or the directory a trailing slash names, there."""

    if name.endswith("/"):
        (directory / name).mkdir()
    else:
        (directory / name).write_text("mine")
