"""Hypothesis profiles: deterministic in CI, exploratory locally.

Select one with the HYPOTHESIS_PROFILE environment variable (default: dev).
deadline=None in both: numeric tests have uneven timing (cold imports, CI runners).
"""

import os

from hypothesis import settings

settings.register_profile(
    "ci", derandomize=True, database=None, deadline=None, print_blob=True
)
settings.register_profile("dev", deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "dev"))
