import pytest

from mbench.packs.finance import PACK
from mbench.packs.loader import load
from mbench.packs.spec import LoadedPack
from tests.packs.finance.partial import FINANCE_INTENTS, attached


@pytest.fixture(scope="module")
def loaded() -> LoadedPack:
    """The pack loaded once, so a load failure fails tests, not collection."""

    return load(PACK)


@pytest.fixture(scope="session")
def partial() -> LoadedPack:
    """The pack with every finance intent attached, loaded once."""

    return load(attached(*FINANCE_INTENTS))
