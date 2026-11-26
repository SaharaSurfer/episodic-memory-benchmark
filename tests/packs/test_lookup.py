import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

import mbench.packs
from mbench.packs.finance import PACK as FINANCE_PACK
from mbench.packs.lookup import (
    NotAPack,
    UnknownPack,
    available_packs,
    find_pack,
)
from tests.packs.base.pack import BASE_PACK

PACKS = mbench.packs.__name__


@pytest.fixture
def packs_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Path]:
    """An empty folder the packs package finds its packs in."""

    monkeypatch.setattr(mbench.packs, "__path__", [str(tmp_path)])
    before = set(sys.modules)

    yield tmp_path

    # Importing a fake pack caches it and binds it on the packs package.
    for name in set(sys.modules) - before:
        if name.startswith(f"{PACKS}."):
            del sys.modules[name]

            attribute = name.removeprefix(f"{PACKS}.")
            if hasattr(mbench.packs, attribute):
                delattr(mbench.packs, attribute)


def _write(root: Path, relative: str, source: str = "") -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source)


def _working_pack(root: Path, name: str) -> None:
    _write(
        root,
        f"{name}/__init__.py",
        "from tests.packs.base.pack import BASE_PACK as PACK\n",
    )


def test_the_available_packs_are_the_subpackages_of_the_packs_package(
    packs_folder: Path,
) -> None:
    _write(packs_folder, "lamps/__init__.py")
    _write(packs_folder, "boats/__init__.py")
    _write(packs_folder, "loader.py")
    _write(packs_folder, "drafts/notes.txt")

    assert available_packs() == ("boats", "lamps")


def test_a_pack_machinery_subpackage_is_not_a_pack(
    packs_folder: Path,
) -> None:
    _write(packs_folder, "lamps/__init__.py")
    _write(packs_folder, "checks/__init__.py")

    assert available_packs() == ("lamps",)


@pytest.mark.parametrize(
    "name",
    ["kites", "registry", "drafts", "checks"],
    ids=["missing", "module", "no_init", "machinery"],
)
def test_an_unknown_pack_is_refused_without_importing_it(
    packs_folder: Path, name: str
) -> None:
    _working_pack(packs_folder, "lamps")
    _working_pack(packs_folder, "boats")
    # Importing either of these would raise instead of refusing the name.
    _write(packs_folder, "registry.py", "raise RuntimeError('imported')\n")
    _write(
        packs_folder, "checks/__init__.py", "raise RuntimeError('imported')\n"
    )
    _write(packs_folder, "drafts/notes.txt")

    with pytest.raises(UnknownPack) as refused:
        find_pack(name)

    assert str(refused.value) == (
        f"no pack named {name!r}; available: boats, lamps"
    )


def test_a_pack_whose_import_fails_raises_its_own_error(
    packs_folder: Path,
) -> None:
    _write(packs_folder, "lamps/__init__.py", "from .wicks import WICK\n")

    with pytest.raises(ModuleNotFoundError, match=r"lamps\.wicks"):
        find_pack("lamps")


@pytest.mark.parametrize(
    "source", ["", "PACK = 1\n"], ids=["without_pack", "pack_not_a_pack"]
)
def test_a_pack_without_a_declared_pack_is_refused(
    packs_folder: Path, source: str
) -> None:
    _write(packs_folder, "lamps/__init__.py", source)

    with pytest.raises(NotAPack, match="^pack 'lamps' has no PACK"):
        find_pack("lamps")


def test_a_pack_is_found_by_its_name(packs_folder: Path) -> None:
    _working_pack(packs_folder, "lamps")

    assert find_pack("lamps") is BASE_PACK


def test_the_finance_pack_is_found_by_its_name() -> None:
    assert find_pack("finance") is FINANCE_PACK
