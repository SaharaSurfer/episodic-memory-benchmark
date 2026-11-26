from importlib import import_module
from pathlib import Path

import mbench.packs
from mbench.packs.declared import Pack

# Pack machinery that is a package itself, so it lives as a subpackage of
# the packs package like a concrete pack; the pack lookup must skip it.
_MACHINERY = frozenset({"checks"})


class UnknownPack(LookupError):
    """A pack name that names no concrete pack."""


class NotAPack(TypeError):
    """A concrete pack that declares no `Pack` as its `PACK`."""


def available_packs() -> tuple[str, ...]:
    """The concrete packs: subpackages of the packs package, bar machinery."""

    folders = (Path(root) for root in mbench.packs.__path__)

    return tuple(
        sorted(
            entry.name
            for folder in folders
            for entry in folder.iterdir()
            if is_pack_folder(entry)
        )
    )


def is_pack_folder(folder: Path) -> bool:
    """Whether a folder in the packs package holds a concrete pack."""

    return (folder / "__init__.py").is_file() and folder.name not in _MACHINERY


def check_pack_name(name: str) -> None:
    """Refuse a name no concrete pack has, without importing any pack."""

    available = available_packs()
    if name not in available:
        raise UnknownPack(
            f"no pack named {name!r}; available: {', '.join(available)}"
        )


def find_pack(name: str) -> Pack:
    """The declared `Pack` of the concrete pack with this name."""

    # Checked before importing: an `ImportError` from inside a pack is that
    # pack's own error, not a sign that no such pack exists.
    check_pack_name(name)

    module = import_module(f"{mbench.packs.__name__}.{name}")

    pack = getattr(module, "PACK", None)
    if not isinstance(pack, Pack):
        raise NotAPack(f"pack {name!r} has no PACK that is a Pack")

    return pack
