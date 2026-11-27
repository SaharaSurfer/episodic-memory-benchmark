import tomllib
from dataclasses import replace
from pathlib import Path

import pytest

from mbench import startup
from mbench.config import BadConfig
from mbench.packs.checks.rules import PackLoadError
from mbench.packs.declared import Pack
from mbench.packs.lookup import NotAPack, find_pack
from mbench.startup import BenchmarkLoadError, load_benchmark
from tests.benchmark_config import SMALL, write_config


def _refused(path: Path) -> BenchmarkLoadError:
    """The error loading the benchmark at the path raises."""

    with pytest.raises(BenchmarkLoadError) as raised:
        load_benchmark(path)

    return raised.value


def test_a_missing_config_names_the_file_and_the_reason(
    tmp_path: Path,
) -> None:
    config = tmp_path / "absent.toml"

    error = _refused(config)

    assert str(error) == f"{config}: No such file or directory"
    assert isinstance(error.__cause__, OSError)


def test_a_config_not_toml_names_the_file(tmp_path: Path) -> None:
    config = write_config(tmp_path, "pack = \n")

    error = _refused(config)

    assert str(error).startswith(f"{config}: not TOML: ")
    assert isinstance(error.__cause__, tomllib.TOMLDecodeError)


# An unknown pack is the config's mistake too, refused as the config loads.
@pytest.mark.parametrize(
    ("old", "new"),
    [('"finance"', '"kites"'), ("[8]", "[7]")],
    ids=["unknown_pack", "bad_level"],
)
def test_a_bad_config_puts_the_file_before_its_message(
    tmp_path: Path, old: str, new: str
) -> None:
    config = write_config(tmp_path, SMALL.replace(old, new))

    error = _refused(config)

    assert isinstance(error.__cause__, BadConfig)
    assert str(error) == f"{config}: {error.__cause__}"


def test_a_pack_declaring_no_pack_gives_its_message_as_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def not_a_pack(name: str) -> Pack:
        raise NotAPack(f"pack {name!r} has no PACK that is a Pack")

    monkeypatch.setattr(startup, "find_pack", not_a_pack)

    error = _refused(write_config(tmp_path))

    assert isinstance(error.__cause__, NotAPack)
    assert str(error) == str(error.__cause__)


def test_a_pack_failing_its_load_checks_is_named_before_its_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The finance pack with its persona files gone: it fails its load checks.
    def without_personas(name: str) -> Pack:
        return replace(find_pack(name), folder=tmp_path)

    monkeypatch.setattr(startup, "find_pack", without_personas)

    error = _refused(write_config(tmp_path))

    assert isinstance(error.__cause__, PackLoadError)
    assert str(error) == f"pack 'finance' {error.__cause__}"
