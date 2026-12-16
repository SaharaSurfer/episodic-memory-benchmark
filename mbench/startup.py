import sys
import tomllib
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from mbench.config import BadConfig, BenchmarkConfig, load_config
from mbench.packs.checks.rules import Check, PackLoadError, PackLoadWarning
from mbench.packs.loader import load
from mbench.packs.lookup import NotAPack, find_pack
from mbench.packs.spec import LoadedPack

COMMITTED_CONFIG = Path(__file__).resolve().parents[1] / "benchmark.toml"

# The rule a pack breaks for each injection no intent shapes. A warning's
# text starts with the rule's name, which is all a warnings filter can match.
_NO_SHAPE = Check.INJECTION_SHAPE_OCCURS


class BenchmarkLoadError(Exception):
    """A config or pack no run can start from; its text is for the reader."""


@dataclass(frozen=True)
class Benchmark:
    """The benchmark config and the loaded pack it names, both checked."""

    config: BenchmarkConfig
    pack: LoadedPack


def load_benchmark(path: Path) -> Benchmark:
    """The benchmark the config file at the path states, its pack loaded."""

    # A mistake in the config or its pack ends with its message, not a
    # traceback: the reader fixes the file, not the code. The first line says
    # what went wrong and where; any lines after it are the details. An
    # unknown pack name is the config's mistake, refused as it loads.
    with saying_file_faults(path, BadConfig, BenchmarkLoadError):
        config = load_config(path)

    return Benchmark(config, _pack(config))


@contextmanager
def saying_file_faults(
    path: Path,
    bad: type[Exception],
    raising: Callable[[str], Exception],
) -> Iterator[None]:
    """Raise a TOML file's faults, and its own `bad` ones, naming the file."""

    try:
        yield
    except OSError as error:
        raise raising(f"{path}: {error.strerror or error}") from error
    except tomllib.TOMLDecodeError as error:
        raise raising(f"{path}: not TOML: {error}") from error
    except bad as error:
        raise raising(f"{path}: {error}") from error


def reload_benchmark(config: BenchmarkConfig) -> Benchmark:
    """The benchmark of a config a start loaded, for a process of its run."""

    # The start showed the load's warnings once, so a worker of the same run
    # loading the pack again shows none.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Benchmark(config, _pack(config))


def _pack(config: BenchmarkConfig) -> LoadedPack:
    """The pack the config names, loaded."""

    # No OSError is caught here: a persona file that cannot be read is a load
    # check failure, and any other error from inside a pack is a bug.
    try:
        return load(find_pack(config.pack))
    except NotAPack as error:
        raise BenchmarkLoadError(str(error)) from error
    except PackLoadError as error:
        # A declared pack has no name of its own, so it is added here.
        raise BenchmarkLoadError(f"pack {config.pack!r} {error}") from error


def start_benchmark(path: Path) -> Benchmark:
    """The benchmark `load_benchmark` gives, for a command starting a run."""

    # The catalogue report lists each injection no intent shapes, so a reader
    # starting a run is told only how many; any other load warning shows
    # whole. Always, whatever the caller's filters, so none goes uncounted.
    recorded: list[warnings.WarningMessage] = []
    try:
        with warnings.catch_warnings(record=True) as recorded:
            warnings.filterwarnings(
                "always", f"{_NO_SHAPE.name} ", PackLoadWarning
            )
            benchmark = load_benchmark(path)
    finally:
        # Shown once the recording ends, so they reach whoever shows
        # warnings outside it, the load's error message after them.
        _show([warning for warning in recorded if not _no_shape(warning)])

    count = sum(_no_shape(warning) for warning in recorded)
    if count:
        injections = "injection" if count == 1 else "injections"
        print(
            f"warning: pack {benchmark.config.pack!r} has {count} {injections}"
            " no intent shapes (python -m mbench catalogue).",
            file=sys.stderr,
        )

    return benchmark


def _show(found: list[warnings.WarningMessage]) -> None:
    """Show each warning as it would have been shown unrecorded."""

    for warning in found:
        warnings.showwarning(
            warning.message,
            warning.category,
            warning.filename,
            warning.lineno,
            warning.file,
            warning.line,
        )


def _no_shape(warning: warnings.WarningMessage) -> bool:
    """Whether the warning is of an injection no intent shapes."""

    message = warning.message
    return (
        isinstance(message, PackLoadWarning)
        and message.failure.check is _NO_SHAPE
    )
