from mbench.core.recipes import RecipeName
from mbench.packs.finance import PACK
from mbench.packs.finance.world import (
    APPLIES_TO_ACCOUNT,
    CARD_ACCOUNT,
    CLOSE_CARD,
    CLOSE_CARD_ACCOUNT,
    CLOSE_DEPOSIT_ACCOUNT,
    DEPOSIT_ACCOUNT,
    HAS_CORRESPONDING_ACCOUNT,
    IS_ABOUT,
    PAYMENT_CARD,
    REPLACES,
    REVERSE_TRANSACTION,
    SERVICE_CASE,
    TRANSACTION,
)
from mbench.packs.spec import (
    BindingType,
    Direction,
    HopType,
    LoadedPack,
    RecipeBinding,
)
from tests.packs.base.shapes import load_disabling

LURE = RecipeName.LURE
FAR_HOLDER = RecipeName.LURE_FAR_HOLDER
FRESH_HOLDER = RecipeName.LURE_FRESH_HOLDER
FORWARD, BACKWARD = Direction.FORWARD, Direction.BACKWARD


def hop(named: str, link: str, way: Direction, holder: str) -> BindingType:
    """The binding type of a lure of the named type on the hop."""

    return BindingType(named, HopType(link, way, holder))


# Every pair the finance pack disables, by why no intent makes its shape.
DISABLED: frozenset[RecipeBinding] = frozenset(
    {
        # A card is issued onto an existing card account by no intent: a
        # credit card account opens with its card.
        (
            FAR_HOLDER,
            hop(PAYMENT_CARD, HAS_CORRESPONDING_ACCOUNT, FORWARD, CARD_ACCOUNT),
        ),
        # A replacement is issued as its predecessor closes, and a fraud
        # report locks its card, each in one step group.
        (FAR_HOLDER, hop(PAYMENT_CARD, REPLACES, FORWARD, PAYMENT_CARD)),
        (FAR_HOLDER, hop(SERVICE_CASE, IS_ABOUT, FORWARD, PAYMENT_CARD)),
        # A card and a case always link to what they are about, so neither
        # is made alone.
        (LURE, BindingType(PAYMENT_CARD)),
        (LURE, BindingType(SERVICE_CASE)),
        # No arc makes both ends of these hops: opening a deposit account
        # forces nothing, a card account forces only its card, and a
        # replacement, a transaction and a case each start on something
        # existing.
        (
            FRESH_HOLDER,
            hop(
                DEPOSIT_ACCOUNT,
                HAS_CORRESPONDING_ACCOUNT,
                BACKWARD,
                PAYMENT_CARD,
            ),
        ),
        (
            FRESH_HOLDER,
            hop(DEPOSIT_ACCOUNT, APPLIES_TO_ACCOUNT, BACKWARD, TRANSACTION),
        ),
        (FRESH_HOLDER, hop(DEPOSIT_ACCOUNT, IS_ABOUT, BACKWARD, SERVICE_CASE)),
        (
            FRESH_HOLDER,
            hop(CARD_ACCOUNT, APPLIES_TO_ACCOUNT, BACKWARD, TRANSACTION),
        ),
        (
            FRESH_HOLDER,
            hop(
                PAYMENT_CARD,
                HAS_CORRESPONDING_ACCOUNT,
                FORWARD,
                DEPOSIT_ACCOUNT,
            ),
        ),
        (FRESH_HOLDER, hop(PAYMENT_CARD, REPLACES, FORWARD, PAYMENT_CARD)),
        (FRESH_HOLDER, hop(PAYMENT_CARD, REPLACES, BACKWARD, PAYMENT_CARD)),
        (FRESH_HOLDER, hop(PAYMENT_CARD, IS_ABOUT, BACKWARD, SERVICE_CASE)),
        (FRESH_HOLDER, hop(SERVICE_CASE, IS_ABOUT, FORWARD, DEPOSIT_ACCOUNT)),
        (FRESH_HOLDER, hop(SERVICE_CASE, IS_ABOUT, FORWARD, PAYMENT_CARD)),
        (FRESH_HOLDER, hop(SERVICE_CASE, IS_ABOUT, FORWARD, TRANSACTION)),
    }
)


# Every MUTATE ActionType the finance pack never injects, as each of its
# steps comes with one on another entity, in the order the pack declares.
DISABLED_MUTATES: tuple[str, ...] = (
    # An account closes with its cards, an `Each` role, in one step group,
    # though the role may bind none.
    CLOSE_DEPOSIT_ACCOUNT,
    CLOSE_CARD_ACCOUNT,
    # A card closes with its account, or as its replacement is issued.
    CLOSE_CARD,
    # A reversal follows the dispute case opened about the transaction, and
    # lands with the case's approval.
    REVERSE_TRANSACTION,
)


def load_finance() -> LoadedPack:
    """The finance pack loaded, warning of exactly what it disables."""

    return load_disabling(PACK, *DISABLED, mutates=DISABLED_MUTATES)
