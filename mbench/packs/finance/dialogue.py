from pathlib import Path

from mbench.packs.declared import Dialogue, SpeakerBlock
from mbench.packs.spec import Actor, Draw, Source, SourceKind

CLIENT = Actor("CLIENT")
BANK = Actor("BANK")

# One customer talks through a whole scenario; the bank sends a new
# operator to each session.
CUSTOMER = SpeakerBlock(
    "customer",
    represents=CLIENT.name,
    role="a retail bank customer talking to their bank",
    personas=Path("personas/customers.jsonl"),
    draw=Draw.PER_SCENARIO,
    asks=True,
)
OPERATOR = SpeakerBlock(
    "operator",
    represents=BANK.name,
    role="a bank employee who states only what the records say",
    personas=Path("personas/operators.jsonl"),
    draw=Draw.PER_SESSION,
    asks=False,
)

# The bank's written notices, which state its changes to an account's terms.
LETTER = "letter"

# The bank's four documents tie, so a document is set only against another
# document, and never against a speaker: a customer reads as unsure, an
# operator as the correction.
SOURCES = (
    Source(CUSTOMER.id, SourceKind.SPEAKER, authority=1),
    Source("app_notification", SourceKind.DOCUMENT, authority=2),
    Source("email", SourceKind.DOCUMENT, authority=2),
    Source(LETTER, SourceKind.DOCUMENT, authority=2),
    Source("statement", SourceKind.DOCUMENT, authority=2),
    Source(OPERATOR.id, SourceKind.SPEAKER, authority=3),
)

# The world is the client's banking relationship.
DIALOGUE = Dialogue(
    actors=(CLIENT, BANK),
    speakers=(CUSTOMER, OPERATOR),
    sources=SOURCES,
    owner=CLIENT.name,
    started_by=CUSTOMER.id,
    # It names no channel, so a session says nothing of how it is held.
    occasion=(
        "The customer has got in touch with the bank to go over their"
        " accounts and recent activity with the operator, one thing at a"
        " time: the customer goes through what they did themselves, and the"
        " operator goes through what the bank did or sent."
    ),
)
