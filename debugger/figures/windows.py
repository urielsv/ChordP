"""Windows and spectral leakage (chapter 05)."""

import numpy as np
import numpy.typing as npt
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from chordp.dsp.windows import WINDOW_NAMES, get_window
from chordp.synth.signals import sine
from debugger.figures.common import FigureSpec

DOC = "05-windows-and-spectral-leakage"


# --- Windows and spectral leakage (chapter 05) ---
WINDOW_N = 64  # samples. Short enough to see the shape, long enough for a clean spectrum.
WINDOW_PAD = 32  # zero-padding factor: the FFT is evaluated at 1/32 bin steps.
FLOOR_DB = -120.0

# Fixed colours so a window keeps its colour across panels and figures.
WINDOW_COLORS = {
    "rectangular": "#636efa",
    "hann": "#00cc96",
    "hamming": "#ffa15a",
    "blackman": "#ef553b",
}


def _magnitude_db(x: npt.NDArray[np.float64], pad: int = WINDOW_PAD) -> npt.NDArray[np.float64]:
    """Zero-padded FFT magnitude in dB relative to its own peak, floored at FLOOR_DB."""
    mag = np.abs(np.fft.rfft(x, n=len(x) * pad))
    return np.maximum(20.0 * np.log10(np.maximum(mag, 1e-300) / mag.max()), FLOOR_DB)


def window_shapes_and_spectra(seed: int) -> go.Figure:
    """Four windows and their zero-padded spectra: main-lobe width against side-lobe height.

    Deterministic; the seed is unused.
    """
    del seed
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Window shapes", "Spectra (dB below the peak)"),
    )
    k = np.arange(WINDOW_N)
    bins = np.arange(WINDOW_N * WINDOW_PAD // 2 + 1) / WINDOW_PAD
    shown = bins <= 8.0
    for name in WINDOW_NAMES:
        w = get_window(name, WINDOW_N)
        fig.add_trace(
            go.Scatter(x=k, y=w, name=name, legendgroup=name, line={"color": WINDOW_COLORS[name]}),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=bins[shown],
                y=_magnitude_db(w)[shown],
                name=name,
                legendgroup=name,
                showlegend=False,
                line={"color": WINDOW_COLORS[name]},
            ),
            row=1,
            col=2,
        )
    fig.update_xaxes(title_text="sample k", row=1, col=1)
    fig.update_yaxes(title_text="w[k]", row=1, col=1)
    fig.update_xaxes(title_text="frequency offset (bins)", row=1, col=2)
    fig.update_yaxes(title_text="dB", range=[-100, 3], row=1, col=2)
    fig.update_layout(template="plotly_white", width=1100, height=450, legend={"y": -0.25})
    return fig


def periodic_vs_symmetric(seed: int) -> go.Figure:
    """Periodic Hann of length N against symmetric Hann of length N: where the extra sample goes.

    Deterministic; the seed is unused.
    """
    del seed
    n = 16
    k = np.arange(n)
    k_dense = np.linspace(0.0, n, 401)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=k_dense,
            y=0.5 - 0.5 * np.cos(2.0 * np.pi * k_dense / n),
            name="one full period (N = 16)",
            line={"dash": "dot"},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=k,
            y=get_window("hann", n),
            name="periodic",
            mode="markers",
            marker={"size": 10},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=k,
            y=get_window("hann", n, periodic=False),
            name="symmetric",
            mode="markers",
            marker={"size": 10, "symbol": "x"},
        )
    )
    fig.update_xaxes(title_text="sample k")
    fig.update_yaxes(title_text="w[k]")
    fig.update_layout(template="plotly_white", width=800, height=450, legend={"y": -0.25})
    return fig


def off_bin_leakage(seed: int) -> go.Figure:
    """A sine on a bin and a sine half a bin off, seen through the rectangular and Hann windows.

    The seed picks the sine's phase.
    """
    phase = float(np.random.default_rng(seed).uniform(0.0, 2.0 * np.pi))
    n = 256
    sr = n  # one second: bin index equals frequency in Hz
    cases = (("on bin (20 Hz)", 20.0), ("half a bin off (20.5 Hz)", 20.5))
    fig = make_subplots(rows=1, cols=2, subplot_titles=[label for label, _ in cases])
    for col, (_, freq) in enumerate(cases, start=1):
        x = sine(freq, sr=sr, duration=1.0, phase=phase)
        for name in ("rectangular", "hann"):
            db = _magnitude_db(x * get_window(name, n), pad=1)
            fig.add_trace(
                go.Scatter(
                    x=np.arange(len(db)),
                    y=db,
                    name=name,
                    legendgroup=name,
                    showlegend=col == 1,
                    line={"color": WINDOW_COLORS[name]},
                    mode="lines+markers",
                    marker={"size": 4},
                ),
                row=1,
                col=col,
            )
    fig.update_xaxes(title_text="bin (Hz)", range=[0, 64])
    fig.update_yaxes(title_text="dB below the peak", range=[-130, 3])
    fig.update_layout(template="plotly_white", width=1100, height=450, legend={"y": -0.25})
    return fig


FIGURES: dict[str, FigureSpec] = {
    "window-shapes-and-spectra": FigureSpec(window_shapes_and_spectra, DOC),
    "periodic-vs-symmetric": FigureSpec(periodic_vs_symmetric, DOC),
    "off-bin-leakage": FigureSpec(off_bin_leakage, DOC),
}
