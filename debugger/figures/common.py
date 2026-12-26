"""What the figure modules of several stages share."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import plotly.graph_objects as go

from chordp.dsp.stft import ComplexArray, RealArray, StftConfig
from debugger.analysis import downsample_heatmap

BLUE, ORANGE, AQUA, PINK, GRAY = "#257de0", "#f47230", "#00b894", "#ee7fac", "#8a8a8a"


@dataclass(frozen=True)
class FigureSpec:
    builder: Callable[[int], go.Figure]
    doc: str  # folder name under docs/figures/


def complex_plane(fig: go.Figure, limit: float, cols: int) -> None:
    """The same square scale on the complex plane of every column."""
    ticks = {"range": [-limit, limit], "dtick": 1 if limit > 2 else 0.5}
    fig.update_xaxes(title_text="real", **ticks)
    for col in range(1, cols + 1):
        fig.update_yaxes(scaleanchor=f"x{col}" if col > 1 else "x", **ticks, row=1, col=col)
    fig.update_yaxes(title_text="imaginary", row=1, col=1)


# --- The debugger's views (issue #29) ---
def stft_axes(spec: ComplexArray, sr: int, config: StftConfig) -> tuple[RealArray, RealArray]:
    """Frame times (s) and bin frequencies (Hz) of an STFT made with `center=True`."""
    times = np.arange(spec.shape[1]) * config.hop / sr
    freqs = np.arange(spec.shape[0]) * sr / config.n_fft
    return times, freqs


def heatmap(
    spec_db: RealArray,
    times: RealArray,
    freqs: RealArray,
    *,
    zmin: float,
    zmax: float,
    colorbar: dict[str, object],
    name: str,
) -> go.Heatmap:
    """A downsampled dB heatmap; the cap on cells is `MAX_HEATMAP_CELLS`."""
    x, y, z = downsample_heatmap(times, freqs, spec_db)
    return go.Heatmap(
        x=x,
        y=y,
        z=z,
        zmin=zmin,
        zmax=zmax,
        colorscale="Viridis",
        colorbar=colorbar,
        name=name,
        hovertemplate="%{x:.3f} s, %{y:.0f} Hz: %{z:.1f} dB<extra>" + name + "</extra>",
    )
