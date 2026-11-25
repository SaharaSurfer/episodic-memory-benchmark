from mbench.packs.checks import PackLoadError
from tests.packs.finance.partial import LATER_INTENT_CHECKS


def test_the_load_fails_only_checks_later_intents_meet(
    partial_error: PackLoadError,
) -> None:
    # Every other check passes, so the intents written so far are sound.
    assert partial_error.checks <= LATER_INTENT_CHECKS
