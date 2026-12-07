from mbench.packs.finance.dialogue import CUSTOMER, OPERATOR
from mbench.packs.spec import LoadedPack


def test_the_customer_asks_for_facts_and_the_operator_does_not(
    loaded: LoadedPack,
) -> None:
    assert loaded.speakers[CUSTOMER.id].asks
    assert not loaded.speakers[OPERATOR.id].asks
