import pytest

from mbench.packs.checks import PackLoadError
from mbench.packs.finance import PACK
from mbench.packs.loader import load
from mbench.packs.spec import LoadedPack
from tests.packs.finance.partial import (
    INTENTS_SO_FAR,
    load_partial,
    partial_load_error,
)


@pytest.fixture(scope="module")
def loaded() -> LoadedPack:
    """The pack loaded once, so a load failure fails tests, not collection."""

    return load(PACK)


@pytest.fixture(scope="session")
def partial() -> LoadedPack:
    """The pack with the intents written so far, past the checks they miss."""

    return load_partial(*INTENTS_SO_FAR)


@pytest.fixture(scope="session")
def partial_error() -> PackLoadError:
    """The error the full load of the pack with those intents raises."""

    return partial_load_error(*INTENTS_SO_FAR)
