"""What a panel declares. The app turns each `Panel` into a page section and one callback."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from chordp.dsp.stft import RealArray
from chordp.synth.chord import ChordConfig, render_chord
from debugger.composition import Registry
from debugger.flags import HIDDEN, SHOWN, AnyFlag, Flag, Value, switch_key
from debugger.settings import SAMPLE_RATE, SETTING_KEYS, Settings, to_chord_config

Id = tuple[str, str]  # (component id, property)


@dataclass(frozen=True)
class Slot:
    """A place in a panel where one implementation of `stage` runs. Its picker is a flag."""

    key: str  # flag key, unique across panels
    label: str
    stage: str  # key of the registry
    oracle: bool = False  # default to the stage's oracle instead of ours

    def flag(self, registry: Registry) -> Flag:
        if self.stage not in registry:
            raise ValueError(
                f"slot {self.key!r} names the unknown stage {self.stage!r}; "
                f"add debugger/composition/{self.stage}.py"
            )
        stage = registry[self.stage]
        default = stage.oracle if self.oracle else stage.ours
        if default is None:
            raise ValueError(f"slot {self.key!r} asks for an oracle; {self.stage!r} has none")
        return Flag(self.key, self.label, tuple(stage.by_name), default)


@dataclass(frozen=True)
class Context:
    """What a panel's `render` gets besides the settings."""

    values: Mapping[str, Value]  # the value of each of the panel's flags
    implementations: Mapping[str, Any]  # slot key to the chosen implementation
    inputs: tuple[Any, ...] = ()  # values of `Panel.inputs`, in order
    time_range: list[float] | None = None  # seconds, shown by the 2D views
    turned_on: bool = False  # the panel's switch is what triggered this render

    def choice(self, key: str) -> str:
        value = self.values[key]
        assert isinstance(value, str), f"{key!r} is not a choice flag"
        return value

    def number(self, key: str) -> float | None:
        """A `NumberFlag`; None when it is blank ("automatic")."""
        value = self.values[key]
        assert not isinstance(value, str), f"{key!r} is not a number flag"
        return value

    def integer(self, key: str) -> int | None:
        """A `NumberFlag` declared with `integer=True`; None when it is blank."""
        value = self.values[key]
        assert value is None or isinstance(value, int), f"{key!r} is not an integer flag"
        return value

    def implementation(self, key: str) -> Any:
        return self.implementations[key]


@dataclass(frozen=True)
class Panel:
    """One section of the debugger page.

    `render` returns one value per entry of `outputs` and raises ValueError on settings it cannot
    show. It is not called while the panel is switched off. `graphs_3d` and `graphs_2d` are the
    ids of the panel's graphs that follow the time range (see `debugger.sync`).
    """

    id: str
    title: str  # label of the on/off switch
    order: int  # position on the page
    body: Callable[[], list[Any]]  # the components, with the ids named in `outputs`
    outputs: tuple[Id, ...]
    render: Callable[[Settings, Context], tuple[Any, ...]]
    inputs: tuple[Id, ...] = field(default=())  # controls of this panel only
    graphs_3d: tuple[str, ...] = field(default=())
    graphs_2d: tuple[str, ...] = field(default=())
    slots: tuple[Slot, ...] = field(default=())  # implementation pickers
    options: tuple[AnyFlag, ...] = field(default=())  # other flags of the panel's stage

    def flags(self, registry: Registry) -> tuple[AnyFlag, ...]:
        """The on/off switch first, then the pickers and the options."""
        switch = Flag(switch_key(self.id), f"Show {self.title}", (SHOWN, HIDDEN), SHOWN)
        return (switch, *(slot.flag(registry) for slot in self.slots), *self.options)

    def context(
        self,
        registry: Registry,
        values: Mapping[str, Value],
        inputs: tuple[Any, ...] = (),
        time_range: list[float] | None = None,
        turned_on: bool = False,
    ) -> Context:
        chosen = {s.key: registry[s.stage].by_name[str(values[s.key])] for s in self.slots}
        return Context(values, chosen, inputs, time_range, turned_on)


def declared_flags(panels: tuple[Panel, ...], registry: Registry) -> tuple[AnyFlag, ...]:
    """Every flag of `panels`. A URL key must not repeat or be that of a setting."""
    flags = tuple(flag for panel in panels for flag in panel.flags(registry))
    taken = set(SETTING_KEYS)
    for flag in flags:
        if flag.key in taken:
            raise ValueError(f"two flags, or a flag and a setting, use the URL key {flag.key!r}")
        taken.add(flag.key)
    return flags


@lru_cache(maxsize=4)
def _render_clip(config: ChordConfig, seed: int) -> RealArray:
    y, _ = render_chord(config, sr=SAMPLE_RATE, seed=seed)
    return y


def clip(settings: Settings) -> RealArray:
    """The synth clip for `settings`, cached so that the panels share one rendering."""
    return _render_clip(to_chord_config(settings), settings.seed)
