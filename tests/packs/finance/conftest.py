import pytest

from mbench.packs.finance import PACK
from mbench.packs.loader import load
from mbench.packs.spec import LoadedPack


@pytest.fixture(scope="session")
def loaded() -> LoadedPack:
    """The pack loaded once, so a load failure fails tests, not collection."""

    return load(PACK)
