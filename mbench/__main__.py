import sys
import tomllib
from argparse import ArgumentParser, ArgumentTypeError
from collections.abc import Sequence
from pathlib import Path

from mbench.config import BadConfig, BenchmarkConfig, load_config
from mbench.packs.checks.rules import PackLoadError
from mbench.packs.loader import load
from mbench.packs.lookup import NotAPack, find_pack
from mbench.packs.spec import LoadedPack
from mbench.scenario.catalogue import Scenario, catalogue, render
from mbench.scenario.choosers import Uniform
from mbench.scenario.generate import generate
from mbench.scenario.key import ScenarioKey

COMMITTED_CONFIG = Path(__file__).resolve().parents[1] / "benchmark.toml"
DEFAULT_SEEDS = 10


def main(argv: Sequence[str] | None = None) -> int:
    """Print the catalogue report of a batch of backbones; the exit status."""

    options = _parser().parse_args(argv)
    config_path: Path = options.config

    # A mistake in the config or its pack ends with its message, not a
    # traceback: the reader fixes the file, not the code. An unknown pack
    # name is the config's mistake, refused as it loads.
    try:
        config = load_config(config_path)
        pack = load(find_pack(config.pack))
    except OSError as error:
        return _fail(f"{config_path}: {error.strerror or error}")
    except tomllib.TOMLDecodeError as error:
        return _fail(f"{config_path}: not TOML: {error}")
    except (BadConfig, NotAPack, PackLoadError) as error:
        return _fail(f"{config_path}: {error}")

    seeds = range(options.seeds)
    batch = [_scenario(key, pack, config) for key in _keys(config, seeds)]

    print(_heading(config, seeds))
    print(render(catalogue(batch, pack)), end="")

    return 0


def _keys(config: BenchmarkConfig, seeds: range) -> list[ScenarioKey]:
    """One key per (seed, `num_sessions` level), seed by seed."""

    return [
        ScenarioKey(seed, level)
        for seed in seeds
        for level in config.grid.num_sessions
    ]


def _scenario(
    key: ScenarioKey, pack: LoadedPack, config: BenchmarkConfig
) -> Scenario:
    """The backbone the key decides, as the catalogue report reads it."""

    base_log, _, report = generate(key, pack, config, Uniform())

    return key, base_log, report


def _heading(config: BenchmarkConfig, seeds: range) -> str:
    """The line saying which batch the report below measures."""

    levels = ", ".join(str(level) for level in config.grid.num_sessions)

    return (
        f"Pack {config.pack!r}, seeds {seeds.start} to {seeds.stop - 1},"
        f" num_sessions {levels}\n"
    )


def _parser() -> ArgumentParser:
    """The command's options."""

    parser = ArgumentParser(
        prog="python -m mbench",
        description=(
            "Generate one backbone per (seed, num_sessions level) of the"
            " benchmark config and print the catalogue report. Writes nothing."
        ),
    )
    parser.add_argument(
        "--seeds",
        type=_positive,
        default=DEFAULT_SEEDS,
        help=f"how many seeds, from 0 (default {DEFAULT_SEEDS})",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=COMMITTED_CONFIG,
        help="the benchmark config (default: the committed benchmark.toml)",
    )

    return parser


def _positive(text: str) -> int:
    """A whole number of one or more, read from an option."""

    try:
        number = int(text)
    except ValueError:
        # Not a number reads as none, so both mistakes get the one message.
        number = 0

    if number < 1:
        raise ArgumentTypeError(f"needs a whole number of 1 or more: {text!r}")

    return number


def _fail(message: str) -> int:
    """Say what went wrong on standard error; the failing exit status."""

    print(f"error: {message}", file=sys.stderr)

    return 1


if __name__ == "__main__":
    sys.exit(main())
