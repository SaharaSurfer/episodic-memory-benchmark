import hashlib
import json
import random

type Label = str | int


def fork_seed(parent: int, *labels: Label) -> int:
    """A seed derived from a parent and labels, stable across processes."""

    # JSON quotes each string and separates the items, so ("a", "bc") and
    # ("ab", "c") encode apart, as do "1" and 1. Python's hash is never used:
    # it changes from one process to the next.
    encoded = json.dumps([parent, *labels], separators=(",", ":"))
    digest = hashlib.sha256(encoded.encode()).digest()

    return int.from_bytes(digest[:8], "big")


def fork_stream(parent: int, *labels: Label) -> random.Random:
    """A random stream of its own, seeded by the derived seed."""

    return random.Random(fork_seed(parent, *labels))
