"""The profile chosen by HYPOTHESIS_PROFILE is the one in effect."""

import os

from hypothesis import settings


def test_ci_profile_is_derandomized() -> None:
    if os.environ.get("HYPOTHESIS_PROFILE") != "ci":
        return
    assert settings().derandomize
    assert settings().database is None
