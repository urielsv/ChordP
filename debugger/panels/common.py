"""What a panel declares. The app turns each `Panel` into a page section and one callback."""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from chordp.dsp.stft import RealArray, Stft
from chordp.synth.chord import ChordConfig, render_chord
from debugger.settings import SAMPLE_RATE, Settings, to_chord_config

Id = tuple[str, str]  # (component id, property)


@dataclass(frozen=True)
class Context:
    """What a panel's `render` gets besides the settings."""

    ours: Stft
    oracle: Stft
    inputs: tuple[Any, ...] = ()  # values of `Panel.inputs`, in order
    time_range: list[float] | None = None  # seconds, shown by the 2D views


@dataclass(frozen=True)
class Panel:
    """One section of the debugger page.

    `render` returns one value per entry of `outputs` and raises ValueError on settings it cannot
    show. `graphs_3d` are the ids of the panel's 3D graphs that follow the time range; their
    scene's x axis must be time, in seconds.
    """

    id: str
    order: int  # position on the page
    body: Callable[[], list[Any]]  # the components, with the ids named in `outputs`
    outputs: tuple[Id, ...]
    render: Callable[[Settings, Context], tuple[Any, ...]]
    inputs: tuple[Id, ...] = field(default=())  # controls of this panel only
    graphs_3d: tuple[str, ...] = field(default=())


@lru_cache(maxsize=4)
def _render_clip(config: ChordConfig, seed: int) -> RealArray:
    y, _ = render_chord(config, sr=SAMPLE_RATE, seed=seed)
    return y


def clip(settings: Settings) -> RealArray:
    """The synth clip for `settings`, cached so that the panels share one rendering."""
    return _render_clip(to_chord_config(settings), settings.seed)
