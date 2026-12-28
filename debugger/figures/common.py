"""What the figure modules of several stages share."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from chordp.dsp.stft import ComplexArray, RealArray, StftConfig
from debugger.analysis import (
    MAX_WATERFALL_CELLS,
    SPECTROGRAM_RANGE_DB,
    downsample_heatmap,
    magnitude_db,
)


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


def difference_figure(
    a: ComplexArray, b: ComplexArray, times: RealArray, freqs: RealArray, names: tuple[str, str]
) -> go.Figure:
    """`a`, `b` and |a - b| in dB on one time axis. 0 dB is the peak magnitude of `b`."""
    ref = float(np.abs(b).max()) or 1.0
    diff_db = magnitude_db(a - b, ref)
    diff_lo, diff_hi = float(diff_db.min()), float(diff_db.max())
    panels = (
        (names[0], magnitude_db(a, ref), -SPECTROGRAM_RANGE_DB, 0.0),
        (names[1], magnitude_db(b, ref), -SPECTROGRAM_RANGE_DB, 0.0),
        (f"difference |{names[0]} - {names[1]}| (own colour scale)", diff_db, diff_lo, diff_hi),
    )
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        subplot_titles=[p[0] for p in panels],
        vertical_spacing=0.07,
    )
    for row, (name, db, lo, hi) in enumerate(panels, start=1):
        fig.add_trace(
            heatmap(
                db,
                times,
                freqs,
                zmin=lo,
                zmax=hi,
                colorbar={"title": "dB", "len": 0.28, "y": 1.0 - (row - 0.5) / 3.0},
                name=name,
            ),
            row=row,
            col=1,
        )
        fig.update_yaxes(title_text="frequency (Hz)", row=row, col=1)
    fig.update_xaxes(title_text="time (s)", row=3, col=1)
    fig.update_layout(template="plotly_white", height=900, showlegend=False, margin={"t": 40})
    return fig


def surface_figure(spec_db: RealArray, times: RealArray, freqs: RealArray) -> go.Figure:
    """A dB spectrogram as a 3D surface, max-pooled to `MAX_WATERFALL_CELLS`.

    Time is on x so that `debugger.sync` can drive the scene's time axis from the 2D views.
    """
    x, f, z = downsample_heatmap(times, freqs, spec_db, MAX_WATERFALL_CELLS)
    fig = go.Figure(
        go.Surface(
            x=x,
            y=f,
            z=np.maximum(z, -SPECTROGRAM_RANGE_DB),
            cmin=-SPECTROGRAM_RANGE_DB,
            cmax=0.0,
            colorscale="Viridis",
            colorbar={"title": "dB"},
            hovertemplate="%{x:.3f} s, %{y:.0f} Hz: %{z:.1f} dB<extra></extra>",
        )
    )
    fig.update_layout(
        template="plotly_white",
        height=600,
        margin={"t": 20, "b": 0},
        scene={
            "xaxis": {"title": "time (s)"},
            # Reversed, so the camera on the -y side sees time run left to right (as in the 2D
            # views) and still has the high frequencies in front of the tall low partials.
            "yaxis": {"title": "frequency (Hz)", "autorange": "reversed"},
            "zaxis": {"title": "magnitude (dB)", "range": [-SPECTROGRAM_RANGE_DB, 0.0]},
            "aspectmode": "manual",
            "aspectratio": {"x": 2.0, "y": 1.2, "z": 0.7},
            "camera": {"eye": {"x": -0.9, "y": -1.9, "z": 1.0}},
        },
    )
    return fig
