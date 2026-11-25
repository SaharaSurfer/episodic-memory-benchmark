import warnings

from mbench.packs.loader import load
from tests.packs.finance.partial import FINANCE_INTENTS, attached

# Twenty-two errands, and `ask_about`.
INTENT_COUNT = 23


def test_the_pack_with_every_intent_loads_with_no_error_and_no_warning() -> (
    None
):
    assert len(FINANCE_INTENTS) == INTENT_COUNT

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load(attached(*FINANCE_INTENTS))
