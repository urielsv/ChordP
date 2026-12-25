"""What a panel declares. The app turns each `Panel` into a page section and one callback."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from chordp.dsp.stft import RealArray
from chordp.synth.chord import ChordConfig, render_chord
from debugger.composition import Registry
from debugger.flags import HIDDEN, SHOWN, Flag, switch_key
from debugger.settings import SAMPLE_RATE, Settings, to_chord_config, to_query

Id = tuple[str, str]  # (component id, property)


@dataclass(frozen=True)
class Slot:
    """A place in a panel where one implementation of `stage` runs. Its picker is a flag."""

    key: str  # flag key, unique across panels
    label: str
    stage: str  # key of the registry
    oracle: bool = False  # default to the stage's oracle instead of ours

    def flag(self, registry: Registry) -> Flag:
        stage = registry[self.stage]
        default = stage.oracle if self.oracle else stage.ours
        return Flag(self.key, self.label, tuple(stage.by_name), default)


@dataclass(frozen=True)
class Context:
    """What a panel's `render` gets besides the settings."""

    choices: Mapping[str, str]  # the value of each of the panel's flags
    implementations: Mapping[str, Any]  # slot key to the chosen implementation
    inputs: tuple[Any, ...] = ()  # values of `Panel.inputs`, in order
    time_range: list[float] | None = None  # seconds, shown by the 2D views
    turned_on: bool = False  # the panel's switch is what triggered this render

    def choice(self, key: str) -> str:
        return self.choices[key]

    def implementation(self, key: str) -> Any:
        return self.implementations[key]


@dataclass(frozen=True)
class Panel:
    """One section of the debugger page.

    `render` returns one value per entry of `outputs` and raises ValueError on settings it cannot
    show. It is not called while the panel is switched off. `graphs_3d` are the ids of the panel's
    3D graphs that follow the time range; their scene's x axis must be time, in seconds.
    """

    id: str
    title: str  # label of the on/off switch
    order: int  # position on the page
    body: Callable[[], list[Any]]  # the components, with the ids named in `outputs`
    outputs: tuple[Id, ...]
    render: Callable[[Settings, Context], tuple[Any, ...]]
    inputs: tuple[Id, ...] = field(default=())  # controls of this panel only
    graphs_3d: tuple[str, ...] = field(default=())
    slots: tuple[Slot, ...] = field(default=())  # implementation pickers
    options: tuple[Flag, ...] = field(default=())  # other flags of the panel's stage

    def flags(self, registry: Registry) -> tuple[Flag, ...]:
        """The on/off switch first, then the pickers and the options."""
        switch = Flag(switch_key(self.id), f"Show {self.title}", (SHOWN, HIDDEN), SHOWN)
        return (switch, *(slot.flag(registry) for slot in self.slots), *self.options)

    def context(
        self,
        registry: Registry,
        choices: Mapping[str, str],
        inputs: tuple[Any, ...] = (),
        time_range: list[float] | None = None,
        turned_on: bool = False,
    ) -> Context:
        implementations = {s.key: registry[s.stage].by_name[choices[s.key]] for s in self.slots}
        return Context(choices, implementations, inputs, time_range, turned_on)


def declared_flags(panels: tuple[Panel, ...], registry: Registry) -> tuple[Flag, ...]:
    """Every flag of `panels`. A key must not repeat or shadow a setting of the URL."""
    flags = tuple(flag for panel in panels for flag in panel.flags(registry))
    taken = {p.split("=")[0] for p in to_query(Settings(hop=1)).lstrip("?").split("&")}
    for flag in flags:
        if flag.key in taken:
            raise ValueError(f"the flag key {flag.key!r} is already used in the URL")
        taken.add(flag.key)
    return flags


@lru_cache(maxsize=4)
def _render_clip(config: ChordConfig, seed: int) -> RealArray:
    y, _ = render_chord(config, sr=SAMPLE_RATE, seed=seed)
    return y


def clip(settings: Settings) -> RealArray:
    """The synth clip for `settings`, cached so that the panels share one rendering."""
    return _render_clip(to_chord_config(settings), settings.seed)
