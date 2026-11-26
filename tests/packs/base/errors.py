import pytest

from mbench.packs.checks.rules import PackLoadError
from mbench.packs.declared import Pack
from mbench.packs.loader import load


def load_error(pack: Pack) -> PackLoadError:
    """The error loading the pack raises."""

    with pytest.raises(PackLoadError) as raised:
        load(pack)

    return raised.value
