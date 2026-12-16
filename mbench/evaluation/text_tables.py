from collections.abc import Sequence

# Printed in place of a number with no answers under it.
NONE = "-"


def table_text(
    header: Sequence[str], rows: Sequence[Sequence[str]], label_columns: int
) -> str:
    """The rows under the header in columns, labels left and numbers right."""

    widths = [
        max(len(row[at]) for row in [header, *rows])
        for at in range(len(header))
    ]
    lines = [
        "  ".join(
            cell.ljust(width) if at < label_columns else cell.rjust(width)
            for at, (cell, width) in enumerate(zip(row, widths, strict=True))
        ).rstrip()
        for row in [header, *rows]
    ]

    return "".join(line + "\n" for line in lines)
