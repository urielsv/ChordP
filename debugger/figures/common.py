"""What the figure modules of several stages share."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import plotly.graph_objects as go

from chordp.dsp.stft import ComplexArray, RealArray, StftConfig
from debugger.analysis import downsample_heatmap


@dataclass(frozen=True)
class FigureSpec:
    builder: Callable[[int], go.Figure]
    doc: str  # folder name under docs/figures/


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
