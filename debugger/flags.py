"""Feature flags: named choices of the debugger, mirrored in the URL.

A flag picks the implementation of a stage, an option of a stage, or whether a panel is shown.
Panels declare them; `Settings.flags` holds the values that differ from the defaults. Flags exist
only in the debugger: the core has no global switches.
"""

from collections.abc import Mapping
from dataclasses import dataclass

SHOWN, HIDDEN = "on", "off"


@dataclass(frozen=True)
class Flag:
    """`key` is the URL query key; the control's component id is `component_id`."""

    key: str
    label: str
    choices: tuple[str, ...]
    default: str

    @property
    def component_id(self) -> str:
        return f"flag-{self.key}"

    @property
    def is_switch(self) -> bool:
        return self.choices == (SHOWN, HIDDEN)

    def to_control(self, value: str) -> object:
        """A switch is a checklist, whose value is the list of ticked boxes."""
        if not self.is_switch:
            return value
        return [SHOWN] if value == SHOWN else []

    def from_control(self, value: object) -> str:
        """Inverse of `to_control`. A cleared dropdown (None) means the default."""
        if self.is_switch:
            return SHOWN if value else HIDDEN
        return value if isinstance(value, str) else self.default


def switch_key(panel_id: str) -> str:
    """The key of the flag that shows or hides a panel."""
    return f"show-{panel_id}"


def non_default(flags: tuple[Flag, ...], values: Mapping[str, str]) -> tuple[tuple[str, str], ...]:
    """`values` as `Settings.flags`: sorted pairs, defaults left out."""
    return tuple(
        sorted((f.key, values[f.key]) for f in flags if values.get(f.key, f.default) != f.default)
    )
