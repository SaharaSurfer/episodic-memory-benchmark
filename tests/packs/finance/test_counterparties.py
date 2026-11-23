from pathlib import Path

import pytest

from mbench.packs.finance import counterparties, generate_counterparties
from mbench.packs.finance.generate_counterparties import (
    FAKER_VERSION,
    generate,
    module_text,
)


def test_the_committed_module_is_what_the_script_writes() -> None:
    committed = Path(counterparties.__file__).read_text()

    assert committed == module_text(generate())


def test_each_committed_pool_has_its_size() -> None:
    assert len(counterparties.MERCHANTS) == 40
    assert len(counterparties.PAYERS) == 10
    assert len(counterparties.BILLERS) == 15
    assert len(counterparties.RECIPIENTS) == 20


def test_the_script_refuses_another_faker_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        generate_counterparties, "installed_faker_version", lambda: "1.0.0"
    )

    with pytest.raises(RuntimeError, match=f"needs Faker {FAKER_VERSION}"):
        generate()
