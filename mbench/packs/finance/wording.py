from mbench.packs.declared import Wording
from mbench.packs.finance.dialogue import BANK, CLIENT
from mbench.packs.finance.world import (
    CHANGE_ACCOUNT_FEE,
    CLOSE_DEPOSIT_ACCOUNT,
    DEPOSIT_ACCOUNT,
    FREEZE_DEPOSIT_ACCOUNT,
    HAS_INTEREST_RATE,
    HAS_MONTHLY_FEE,
    HAS_STATUS,
    OPEN_DEPOSIT_ACCOUNT,
    PRODUCT_NAME,
    REPRICE_DEPOSIT_ACCOUNT,
    UNFREEZE_DEPOSIT_ACCOUNT,
)

# Every string is a placeholder until the broker is tried on it.
WORDING = Wording(
    verbs={
        OPEN_DEPOSIT_ACCOUNT: "opened {referent}",
        REPRICE_DEPOSIT_ACCOUNT: "changed the interest rate on {referent}",
        CHANGE_ACCOUNT_FEE: "changed the monthly fee on {referent}",
        FREEZE_DEPOSIT_ACCOUNT: "froze {referent}",
        UNFREEZE_DEPOSIT_ACCOUNT: "unfroze {referent}",
        CLOSE_DEPOSIT_ACCOUNT: "closed {referent}",
    },
    noun_phrases={
        (DEPOSIT_ACCOUNT, PRODUCT_NAME): "the product name of {holder}",
        (DEPOSIT_ACCOUNT, HAS_STATUS): "the status of {holder}",
        (DEPOSIT_ACCOUNT, HAS_INTEREST_RATE): "the interest rate on {holder}",
        (DEPOSIT_ACCOUNT, HAS_MONTHLY_FEE): "the monthly fee on {holder}",
    },
    # The last four's hint says "ending 4471", so the template doesn't.
    mentions={DEPOSIT_ACCOUNT: "the {kind} account {lastFour}"},
    type_nouns={DEPOSIT_ACCOUNT: "account"},
    actor_nouns={CLIENT.name: "the customer", BANK.name: "the bank"},
)
