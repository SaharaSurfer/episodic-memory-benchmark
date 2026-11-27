import tomllib
from dataclasses import dataclass
from pathlib import Path

from mbench.config import BadConfig, BenchmarkConfig, load_config
from mbench.packs.checks.rules import PackLoadError
from mbench.packs.loader import load
from mbench.packs.lookup import NotAPack, find_pack
from mbench.packs.spec import LoadedPack

COMMITTED_CONFIG = Path(__file__).resolve().parents[1] / "benchmark.toml"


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
    # what went wrong and where; any lines after it are the details.
    try:
        config = load_config(path)
    except OSError as error:
        raise BenchmarkLoadError(
            f"{path}: {error.strerror or error}"
        ) from error
    except tomllib.TOMLDecodeError as error:
        raise BenchmarkLoadError(f"{path}: not TOML: {error}") from error
    except BadConfig as error:
        # An unknown pack name is the config's mistake, refused as it loads.
        raise BenchmarkLoadError(f"{path}: {error}") from error

    # No OSError is caught here: a persona file that cannot be read is a load
    # check failure, and any other error from inside a pack is a bug.
    try:
        pack = load(find_pack(config.pack))
    except NotAPack as error:
        raise BenchmarkLoadError(str(error)) from error
    except PackLoadError as error:
        # A declared pack has no name of its own, so it is added here.
        raise BenchmarkLoadError(f"pack {config.pack!r} {error}") from error

    return Benchmark(config, pack)
