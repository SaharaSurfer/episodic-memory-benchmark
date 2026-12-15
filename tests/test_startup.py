import tomllib
import warnings
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from mbench import startup
from mbench.config import BadConfig
from mbench.packs.checks.rules import (
    Check,
    Failure,
    PackLoadError,
    PackLoadWarning,
)
from mbench.packs.declared import Pack
from mbench.packs.lookup import NotAPack, find_pack
from mbench.startup import (
    Benchmark,
    BenchmarkLoadError,
    load_benchmark,
    reload_benchmark,
    start_benchmark,
)
from tests.benchmark_config import FINANCE_DISABLED, LEVEL, SMALL, write_config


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
# SMALL writes "[LEVEL]" once, as its num_sessions levels, so the bad level
# replaces that alone.
@pytest.mark.parametrize(
    ("old", "new"),
    [('"finance"', '"kites"'), (f"[{LEVEL}]", "[7]")],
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


# A load warning that is not of an injection no intent shapes.
STUCK = Failure(Check.STATUS_REACHES_TERMINAL, ("card", "frozen"))
# The pack the scripted loads name.
KITES = "kites"


@pytest.fixture(scope="module")
def small(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Benchmark]:
    """The small config's benchmark, its load warnings unseen."""

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PackLoadWarning)
        yield load_benchmark(write_config(tmp_path_factory.mktemp("small")))


def _scripted(
    benchmark: Benchmark, failures: list[Failure]
) -> Callable[[Path], Benchmark]:
    """A load of the kites pack that warns of each failure, in order."""

    def load(path: Path) -> Benchmark:
        for failure in failures:
            # Pointing here, so a test can see where a shown warning points.
            warnings.warn(PackLoadWarning(failure), stacklevel=1)

        return replace(benchmark, config=replace(benchmark.config, pack=KITES))

    return load


def _no_shape_failure(*names: str) -> Failure:
    """A failure of the rule that an injection's shape occurs."""

    return Failure(Check.INJECTION_SHAPE_OCCURS, names)


def _messages(caught: pytest.WarningsRecorder) -> list[str]:
    """The text of each warning caught, in order."""

    return [str(warning.message) for warning in caught.list]


def test_a_load_warns_of_each_injection_without_a_shape(
    tmp_path: Path,
) -> None:
    with pytest.warns(PackLoadWarning) as caught:
        load_benchmark(write_config(tmp_path))

    messages = _messages(caught)
    assert len(messages) == FINANCE_DISABLED
    assert all(text.startswith("INJECTION_SHAPE_OCCURS ") for text in messages)


def test_the_line_counts_and_names_the_pack_loaded(
    small: Benchmark,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    failures = [
        _no_shape_failure("lure", "card"),
        _no_shape_failure("lure", "deposit"),
        _no_shape_failure("close_card"),
    ]
    monkeypatch.setattr(startup, "load_benchmark", _scripted(small, failures))

    start_benchmark(Path("kites.toml"))

    assert capsys.readouterr().err == (
        "warning: pack 'kites' has 3 injections no intent shapes"
        " (python -m mbench catalogue).\n"
    )


def test_a_single_injection_without_a_shape_is_one_injection(
    small: Benchmark,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    scripted = _scripted(small, [_no_shape_failure("close_card")])
    monkeypatch.setattr(startup, "load_benchmark", scripted)

    start_benchmark(Path("kites.toml"))

    assert "has 1 injection no intent shapes" in capsys.readouterr().err


def test_a_pack_disabling_no_injection_prints_nothing(
    small: Benchmark,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(startup, "load_benchmark", _scripted(small, []))

    start_benchmark(Path("kites.toml"))

    assert capsys.readouterr().err == ""


# A caller's filters would drop the warnings after the first start, or all
# of them, and the line would count too few.
def test_every_start_counts_whatever_the_callers_filters(
    small: Benchmark,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    scripted = _scripted(small, [_no_shape_failure("close_card")])
    monkeypatch.setattr(startup, "load_benchmark", scripted)

    for action in ("default", "ignore"):
        with warnings.catch_warnings():
            warnings.simplefilter(action)
            start_benchmark(Path("kites.toml"))
            start_benchmark(Path("kites.toml"))

    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 4
    assert all("has 1 injection no intent shapes" in line for line in lines)


def test_another_load_warning_is_still_shown_whole(
    small: Benchmark,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    no_init = Failure(Check.INIT_ON_EVERY_TYPE, ("kite",))
    failures = [STUCK, _no_shape_failure("close_card"), no_init]
    monkeypatch.setattr(startup, "load_benchmark", _scripted(small, failures))

    with pytest.warns(PackLoadWarning) as caught:
        start_benchmark(Path("kites.toml"))

    assert _messages(caught) == [str(STUCK), str(no_init)]
    # Each still points where it was raised.
    assert {warning.filename for warning in caught.list} == {__file__}
    assert "has 1 injection no intent shapes" in capsys.readouterr().err


def test_a_start_that_fails_shows_the_other_warnings_and_no_count(
    small: Benchmark,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    scripted = _scripted(small, [_no_shape_failure("close_card"), STUCK])

    def refused(path: Path) -> Benchmark:
        scripted(path)
        raise BenchmarkLoadError("what went wrong")

    monkeypatch.setattr(startup, "load_benchmark", refused)

    with pytest.warns(PackLoadWarning) as caught:
        with pytest.raises(BenchmarkLoadError):
            start_benchmark(Path("kites.toml"))

    assert _messages(caught) == [str(STUCK)]
    assert capsys.readouterr().err == ""


def test_a_benchmark_reloaded_from_its_config_shows_no_warning(
    small: Benchmark,
) -> None:
    # Whatever the caller's filters: a worker's would show every warning.
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        reloaded = reload_benchmark(small.config)

    assert recorded == []
    assert reloaded.config == small.config
    assert reloaded.pack.action_types.keys() == small.pack.action_types.keys()
