from pathlib import Path

# The committed config with only its cheapest num_sessions level, so a run
# takes a second.
SMALL = """\
pack = "finance"

[tiers]
edges = [8, 16, 28, 44]
mix = [1, 2, 1]

[grid]
num_sessions = [8]
versions = [1, 2, 4]
mode = ["latest", "dated"]
lures = [0, 1, 2]
status = ["answerable", "conflicting", "absent"]
hops = [0, 1]
m = 3
"""


def write_config(folder: Path, text: str = SMALL) -> Path:
    """A config file holding the text, in the folder."""

    path = folder / "benchmark.toml"
    path.write_text(text)

    return path
