import os

from hypothesis import settings

# The mutation run needs repeatable verdicts: a fixed example sequence, no
# example database carried between mutants, and no deadline, since the
# mutation tool's dispatch makes every call slower.
settings.register_profile(
    "mutation", derandomize=True, database=None, deadline=None
)

# Workers sharing every core slow each example, so a deadline timed on a
# serial run fails at random under xdist. A serial run keeps the deadline.
settings.register_profile("parallel", deadline=None)
if "PYTEST_XDIST_WORKER" in os.environ:
    settings.load_profile("parallel")
