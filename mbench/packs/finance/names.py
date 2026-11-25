from functools import cache


# Kept per name: equality and hashing of a name ask for it every time.
@cache
def normalised(name: str) -> str:
    """The name case folded, with punctuation and spaces stripped."""

    return "".join(c for c in name.casefold() if c.isalnum())
