from mbench.packs.finance.dialogue import CUSTOMER, OPERATOR
from mbench.packs.spec import LoadedPack


def test_the_customer_asks_for_facts_and_the_operator_does_not(
    loaded: LoadedPack,
) -> None:
    assert loaded.speakers[CUSTOMER.id].asks
    assert not loaded.speakers[OPERATOR.id].asks


def test_the_customer_starts_the_conversation_on_the_finance_occasion(
    loaded: LoadedPack,
) -> None:
    assert loaded.started_by == CUSTOMER.id
    assert loaded.occasion == (
        "The customer has got in touch with the bank to go over their"
        " accounts and recent activity with the operator, one thing at a"
        " time: the customer goes through what they did themselves, and the"
        " operator goes through what the bank did or sent."
    )
