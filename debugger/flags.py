"""Feature flags: named values of the debugger, mirrored in the URL.

A flag picks the implementation of a stage, an option of a stage, or whether a panel is shown.
Panels declare them; `Settings.flags` holds, as URL text, the ones that differ from the default.
Flags exist only in the debugger: the core has no global switches.

Both kinds of flag convert between three forms: the URL text (`parse`, `format`), the value the
panel gets, and what the Dash control holds (`from_control`, `to_control`).
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass

SHOWN, HIDDEN = "on", "off"

Value = str | int | float | None


@dataclass(frozen=True)
class Flag:
    """One of a few named choices. `key` is the URL query key."""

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

    def parse(self, text: str) -> str:
        if text not in self.choices:
            raise ValueError(f"unknown {self.key} {text!r}; choose from {self.choices}")
        return text

    def format(self, value: Value) -> str:
        return str(value)

    def to_control(self, value: Value) -> object:
        """A switch is a checklist, whose value is the list of ticked boxes."""
        if not self.is_switch:
            return value
        return [SHOWN] if value == SHOWN else []

    def from_control(self, value: object) -> str:
        """Inverse of `to_control`. A cleared dropdown (None) means the default."""
        if self.is_switch:
            return SHOWN if value else HIDDEN
        return value if isinstance(value, str) else self.default


@dataclass(frozen=True)
class NumberFlag:
    """A number between `minimum` and `maximum`: a threshold, a kernel size, a tolerance.

    `default=None` means "automatic": the box starts blank and the panel gets None. `integer` gives
    the panel an int, and only `minimum` plus a multiple of `step` is valid (odd kernel sizes are
    `minimum=1, step=2`). For a float, `step` is only the increment of a slider.
    """

    key: str
    label: str
    minimum: float
    maximum: float
    step: float
    default: int | float | None
    integer: bool = False
    slider: bool = False

    def __post_init__(self) -> None:
        if not all(map(math.isfinite, (self.minimum, self.maximum, self.step))):
            raise ValueError(f"{self.key}: minimum, maximum and step must be finite")
        if not (self.minimum < self.maximum and self.step > 0):
            raise ValueError(f"{self.key}: needs minimum < maximum and step > 0")
        if self.integer and (self.minimum % 1 or self.step % 1):
            raise ValueError(f"{self.key}: an integer flag needs a whole minimum and step")
        if self.slider and self.default is None:
            raise ValueError(f"{self.key}: a slider cannot be blank, give it a default")
        if self.default is not None:
            self._check(self.default)

    @property
    def component_id(self) -> str:
        return f"flag-{self.key}"

    @property
    def hint(self) -> str:
        """The valid values, for the label of the control."""
        step = f", step {self.step:g}" if self.integer and self.step != 1 else ""
        return f"{self.minimum:g} to {self.maximum:g}{step}"

    def _check(self, number: float) -> int | float:
        # A comparison with NaN is False, so this also rejects NaN.
        if not self.minimum <= number <= self.maximum:
            raise ValueError(
                f"{self.key} must be from {self.minimum:g} to {self.maximum:g}, got {number:g}"
            )
        if not self.integer:
            return float(number)
        if (number - self.minimum) % self.step:
            raise ValueError(
                f"{self.key} must be {self.minimum:g} plus a multiple of {self.step:g}, "
                f"got {number:g}"
            )
        return int(number)

    def parse(self, text: str) -> int | float:
        try:
            number = float(text)
        except ValueError:
            raise ValueError(f"{self.key} must be a number, got {text!r}") from None
        return self._check(number)

    def format(self, value: Value) -> str:
        """The shortest text that parses back to `value`."""
        return "" if value is None else repr(value).removesuffix(".0")

    def to_control(self, value: Value) -> object:
        return value

    def from_control(self, value: object) -> int | float | None:
        """A cleared box (None or "") means the default. Raises ValueError out of range."""
        if value is None or value == "":
            return self.default
        return self.parse(str(value))


AnyFlag = Flag | NumberFlag


def switch_key(panel_id: str) -> str:
    """The key of the flag that shows or hides a panel."""
    return f"show-{panel_id}"


def flag_values(
    flags: tuple[AnyFlag, ...], stored: tuple[tuple[str, str], ...]
) -> dict[str, Value]:
    """The value of every flag, given `Settings.flags`."""
    text = dict(stored)
    return {f.key: f.parse(text[f.key]) if f.key in text else f.default for f in flags}


def non_default(
    flags: tuple[AnyFlag, ...], values: Mapping[str, Value]
) -> tuple[tuple[str, str], ...]:
    """`values` as `Settings.flags`: sorted pairs, defaults left out."""
    return tuple(
        sorted(
            (f.key, f.format(values[f.key]))
            for f in flags
            if values.get(f.key, f.default) != f.default
        )
    )
