"""The shape of a registry entry."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class StageImplementations:
    """The implementations of one stage by name. All satisfy the stage's Protocol."""

    by_name: Mapping[str, Any]
    ours: str  # the name a view uses unless told otherwise
    oracle: str  # the name an A/B view compares against


Registry = Mapping[str, StageImplementations]
