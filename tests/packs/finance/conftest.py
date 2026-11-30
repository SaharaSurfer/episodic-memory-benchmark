import pytest

from mbench.packs.spec import LoadedPack
from tests.packs.finance.shapes import load_finance


@pytest.fixture(scope="session")
def loaded() -> LoadedPack:
    """The pack loaded once, so a load failure fails tests, not collection."""

    return load_finance()
