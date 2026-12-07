from pathlib import Path

from tests.packs.finance.shapes import DISABLED, DISABLED_MUTATES

# The committed config with only its cheapest num_sessions level, so a run
# takes a second.
SMALL = """\
pack = "finance"

[tiers]
edges = [8, 16, 28, 44]
mix = [1, 2, 1]

[texts]
format_note = "Read the blocks."

[broker]
model = "lab/model-1"
provider = "host/fp8"
sampling = {}
disclosures_per_turn = 3
turn_regenerations = 3
session_rerenders = 2
soft_retries = 2

[grid]
num_sessions = [8]
versions = [1, 2, 4]
mode = ["latest", "dated"]
lures = [0, 1, 2]
status = ["answerable", "conflicting", "absent"]
hops = [0, 1]
m = 3

[challenge]
first_date = [2020-01-01, 2024-12-31]
backbone_draws = 5
update_slots = 8
init_slots = 6
double_disclosure_slots = 2
near_edits = 3
far_holders = 3
decoy_bindings = 3
decoy_radius = 1
lure_update_probability = 0.5
lure_rebuilds = 1
restarts = 3
event_cue_weight = 3
coarse_cue_weight = 2
exact_cue_weight = 1
exact_cue_share = 0.2
"""

# How many injections the finance pack disables, each a load warning.
FINANCE_DISABLED = len(DISABLED) + len(DISABLED_MUTATES)

# The line a start prints for those, before any other output to standard
# error.
FINANCE_LINE = (
    f"warning: pack 'finance' has {FINANCE_DISABLED} injections no intent"
    " shapes (python -m mbench catalogue).\n"
)


def write_config(folder: Path, text: str = SMALL) -> Path:
    """A config file holding the text, in the folder."""

    path = folder / "benchmark.toml"
    path.write_text(text)

    return path
