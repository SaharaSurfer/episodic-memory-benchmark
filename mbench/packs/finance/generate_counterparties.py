import json
from collections.abc import Mapping
from importlib.metadata import version
from pathlib import Path

from faker import Faker

from mbench.packs.finance.names import normalised

# Faker reproduces a seed's output only on the version that made it, so
# the script runs on this version alone and its output is committed.
FAKER_VERSION = "40.63.0"
LOCALE = "en_US"
SEED = 20261108

# Pools in the order they are drawn, each with its size and the Faker
# method that names its members.
POOLS: Mapping[str, tuple[int, str]] = {
    "merchants": (40, "company"),
    "payers": (10, "company"),
    "billers": (15, "company"),
    "recipients": (20, "name"),
}

# Generous: a fresh name is many times likelier than a repeat.
MAX_DRAWS = 10_000

# Running this script imports the pack, and the pack imports this module.
# So regenerate before changing what the pack imports from it. If the pack
# already fails to import, restore the committed module, then rerun.
MODULE = Path(__file__).with_name("counterparties.py")


def installed_faker_version() -> str:
    """The version of Faker this interpreter would import."""

    return version("faker")


def generate() -> dict[str, tuple[str, ...]]:
    """Every pool's names, drawn from the seeded Faker."""

    installed = installed_faker_version()
    if installed != FAKER_VERSION:
        raise RuntimeError(
            f"needs Faker {FAKER_VERSION}, found {installed}: another "
            "version draws other names from the same seed"
        )

    fake = Faker(LOCALE)
    fake.seed_instance(SEED)

    # No two names across the pools are one counterparty once normalised.
    seen: set[str] = set()
    pools: dict[str, tuple[str, ...]] = {}

    for pool, (size, method) in POOLS.items():
        draw = getattr(fake, method)
        names: list[str] = []

        for _ in range(MAX_DRAWS):
            if len(names) == size:
                break
            name: str = draw()
            key = normalised(name)
            if key not in seen:
                seen.add(key)
                names.append(name)
        else:
            raise RuntimeError(f"drew too few distinct names for {pool}")

        pools[pool] = tuple(names)

    return pools


def module_text(pools: Mapping[str, tuple[str, ...]]) -> str:
    """The pools as a module of string tuples and a mapping, ruff-formatted."""

    lines = [
        f"# Written by {Path(__file__).name} with Faker {FAKER_VERSION}, "
        f"locale {LOCALE},",
        f"# seed {SEED}. Run that script to change it; do not edit by hand.",
        "",
        "from collections.abc import Mapping",
    ]

    for pool, names in pools.items():
        lines += ["", f"{pool.upper()} = ("]
        lines += [
            f"    {json.dumps(name, ensure_ascii=False)}," for name in names
        ]
        lines.append(")")

    # The pools by name, so readers never list the pools themselves.
    lines += ["", "COUNTERPARTY_LISTS: Mapping[str, tuple[str, ...]] = {"]
    lines += [f"    {json.dumps(pool)}: {pool.upper()}," for pool in pools]
    lines.append("}")

    return "\n".join(lines) + "\n"


def main() -> None:
    """Write the generated module beside this script."""

    MODULE.write_text(module_text(generate()))
    print(f"wrote {MODULE}")


if __name__ == "__main__":
    main()
