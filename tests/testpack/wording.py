from mbench.packs.spec import Direction, Wording
from tests.testpack.values import (
    ACTIVE,
    APPROVED,
    CLOSED,
    DENIED,
    FROZEN,
    LOCKED,
    UNDER_REVIEW,
)

# Its one hop override leaves the case's link to the core's own hop phrase.
WORDING = Wording(
    verbs={
        "OPEN_DEPOSIT_ACCOUNT": "opened {referent}",
        "ISSUE_CARD": "issued {referent}",
        "ISSUE_REPLACEMENT_CARD": "issued {referent} as a replacement",
        "REPORT_FRAUD": "opened {referent}",
        "REQUEST_CARD": "opened {referent}",
        "REPRICE_DEPOSIT_ACCOUNT": "changed the interest rate on {referent}",
        "CHANGE_ACCOUNT_FEE": "changed the monthly fee on {referent}",
        "FREEZE_DEPOSIT_ACCOUNT": "froze {referent}",
        "UNFREEZE_DEPOSIT_ACCOUNT": "unfroze {referent}",
        "CLOSE_DEPOSIT_ACCOUNT": "closed {referent}",
        "ACTIVATE_CARD": "activated {referent}",
        "LOCK_CARD": "locked {referent}",
        "UNLOCK_CARD": "unlocked {referent}",
        "CLOSE_CARD": "closed {referent}",
        "REVIEW_CASE": "started reviewing {referent}",
        "APPROVE_CASE": "approved {referent}",
        "DENY_CASE": "denied {referent}",
        "CLOSE_CASE": "closed {referent}",
    },
    noun_phrases={
        ("DEPOSIT_ACCOUNT", "productName"): "the product name of {holder}",
        ("DEPOSIT_ACCOUNT", "hasStatus"): "the status of {holder}",
        ("DEPOSIT_ACCOUNT", "hasInterestRate"): "the interest rate on {holder}",
        ("DEPOSIT_ACCOUNT", "hasMonthlyFee"): "the monthly fee on {holder}",
        ("PAYMENT_CARD", "hasStatus"): "the status of {holder}",
        ("SERVICE_CASE", "hasStatus"): "the status of {holder}",
    },
    mentions={
        "DEPOSIT_ACCOUNT": "the {kind} account {lastFour}",
        "PAYMENT_CARD": "the {cardType} card {lastFour}",
        "SERVICE_CASE": "the {kind} {caseNumber}",
    },
    type_nouns={
        "DEPOSIT_ACCOUNT": "account",
        "PAYMENT_CARD": "card",
        "SERVICE_CASE": "case",
    },
    init_phrases={
        "DEPOSIT_ACCOUNT": "{referent} was opened",
        "PAYMENT_CARD": "{referent} was issued",
        "SERVICE_CASE": "{referent} was opened",
    },
    status_phrases={
        ("DEPOSIT_ACCOUNT", ACTIVE): "{referent} was unfrozen",
        ("DEPOSIT_ACCOUNT", FROZEN): "{referent} was frozen",
        ("DEPOSIT_ACCOUNT", CLOSED): "{referent} was closed",
        ("PAYMENT_CARD", ACTIVE): "{referent} became active",
        ("PAYMENT_CARD", LOCKED): "{referent} was locked",
        ("PAYMENT_CARD", CLOSED): "{referent} was closed",
        ("SERVICE_CASE", UNDER_REVIEW): "{referent} went under review",
        ("SERVICE_CASE", APPROVED): "{referent} was approved",
        ("SERVICE_CASE", DENIED): "{referent} was denied",
        ("SERVICE_CASE", CLOSED): "{referent} was closed",
    },
    link_phrases={
        "hasCorrespondingAccount": "draws on",
        "replaces": "stands in for",
        "isAbout": "concerns",
    },
    actor_nouns={"CLIENT": "customer", "BANK": "lender"},
    source_nouns={
        "app_notification": "push alert",
        "email": "message",
        "letter": "notice",
        "statement": "monthly statement",
    },
    render_examples=("ending 9182", "7.50%", "$88.00"),
    hops={
        ("hasCorrespondingAccount", Direction.FORWARD): (
            "the account {mention} draws on"
        ),
    },
)
