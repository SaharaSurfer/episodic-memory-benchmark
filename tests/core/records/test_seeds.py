import random

import pytest

from mbench.core.records.seeds import Label, fork_seed, fork_stream

type Fork = tuple[int, tuple[Label, ...]]


def test_a_derived_seed_is_pinned_across_hash_and_encoding_changes() -> None:
    # Python's own hash changes between processes; this value must not.
    assert fork_seed(42, "dry run", 3, "open_account") == 18083382092679140828


# Each pair names the encoding or hashing bug that would make it collide.
@pytest.mark.parametrize(
    ("first", "second"),
    [
        pytest.param((42, ("calendar",)), (42, ("caps",)), id="labels ignored"),
        pytest.param(
            (42, ("chooser", "ids")),
            (42, ("ids", "chooser")),
            id="labels sorted",
        ),
        pytest.param(
            (1, ("calendar",)), (2, ("calendar",)), id="parent ignored"
        ),
        pytest.param(
            (42, ("a", "bc")),
            (42, ("ab", "c")),
            id="labels joined without a break",
        ),
        pytest.param((42, ("1",)), (42, (1,)), id="labels turned to text"),
        pytest.param(
            (42, ('a","b',)), (42, ("a", "b")), id="separator inside a label"
        ),
    ],
)
def test_different_inputs_give_different_seeds(
    first: Fork, second: Fork
) -> None:
    (first_parent, first_labels), (second_parent, second_labels) = first, second

    assert fork_seed(first_parent, *first_labels) != fork_seed(
        second_parent, *second_labels
    )


def test_a_stream_is_a_random_of_the_derived_seed() -> None:
    stream = fork_stream(42, "caps")
    expected = random.Random(fork_seed(42, "caps"))

    assert [stream.random() for _ in range(5)] == [
        expected.random() for _ in range(5)
    ]
