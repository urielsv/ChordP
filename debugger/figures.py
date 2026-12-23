"""Figure builders: a seed in, a Plotly figure out. Shared by doc figures and the debugger."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from chordp.synth.signals import alias_frequency, sine

SR = 10  # Hz. Deliberately tiny so that individual samples are visible.
FREQ = 8.0  # Hz. Above Nyquist (5 Hz), so it folds to |8 - 10| = 2 Hz.
DURATION = 1.0
DENSE_SR = 1000  # Hz. Stands in for the continuous-time signal.


def aliasing_fold(seed: int) -> go.Figure:
    """A tone above Nyquist and its alias share the same samples; the fold curve explains why.

    The seed picks the tone's phase.
    """
    phase = float(np.random.default_rng(seed).uniform(0.0, 2.0 * np.pi))
    alias = alias_frequency(FREQ, SR)
    t_dense = np.arange(int(DENSE_SR * DURATION)) / DENSE_SR
    t_samples = np.arange(int(SR * DURATION)) / SR
    tone = sine(FREQ, sr=DENSE_SR, duration=DURATION, phase=phase)
    alias_curve = sine(alias, sr=DENSE_SR, duration=DURATION, phase=phase)
    samples = sine(FREQ, sr=SR, duration=DURATION, phase=phase)

    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.55, 0.45],
        subplot_titles=(
            f"{FREQ:g} Hz sampled at {SR} Hz looks like {abs(alias):g} Hz",
            "Apparent frequency against true frequency",
        ),
    )
    fig.add_trace(go.Scatter(x=t_dense, y=tone, name="tone above Nyquist"), row=1, col=1)
    fig.add_trace(
        go.Scatter(x=t_samples, y=samples, mode="markers", name="samples", marker={"size": 10}),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=t_dense, y=alias_curve, name="alias", line={"dash": "dash"}), row=1, col=1
    )
    f_true = np.linspace(0.0, 2.5 * SR, 501)
    f_apparent = np.abs([alias_frequency(float(f), SR) for f in f_true])
    fig.add_trace(go.Scatter(x=f_true, y=f_apparent, name="apparent frequency"), row=1, col=2)
    fig.add_trace(
        go.Scatter(x=[FREQ], y=[abs(alias)], mode="markers", name="this tone", marker={"size": 12}),
        row=1,
        col=2,
    )
    # plotly's stub types row/col as str, but ints are the documented usage.
    fig.add_vline(
        x=SR / 2,
        line_dash="dot",
        annotation_text="Nyquist",
        row=1,  # pyright: ignore[reportArgumentType]
        col=2,  # pyright: ignore[reportArgumentType]
    )
    fig.update_xaxes(title_text="time (s)", row=1, col=1)
    fig.update_yaxes(title_text="amplitude", row=1, col=1)
    fig.update_xaxes(title_text="true frequency (Hz)", row=1, col=2)
    fig.update_yaxes(title_text="apparent frequency (Hz)", row=1, col=2)
    fig.update_layout(template="plotly_white", width=1100, height=450, legend={"y": -0.25})
    return fig


PHASOR_SR = 64  # Hz. One second of signal is 64 samples.
PHASOR_TONE = 3.0  # Hz, amplitude 1.
PHASOR_PROBES = (1.0, 3.0, 5.0)  # Hz. Below, at and above the tone.


def phasor_sum(seed: int) -> go.Figure:
    """The points $x[n] e^{-i 2\\pi f n / f_s}$ in the complex plane, for three probe frequencies.

    Their mean (the center of mass) leaves the origin only when the probe matches the tone.
    The seed picks the tone's phase, which rotates the match's center of mass but not its length.
    """
    phase = float(np.random.default_rng(seed).uniform(0.0, 2.0 * np.pi))
    n = np.arange(PHASOR_SR)
    x = sine(PHASOR_TONE, sr=PHASOR_SR, duration=1.0, phase=phase)
    titles = tuple(f"probe {f:g} Hz" for f in PHASOR_PROBES)
    fig = make_subplots(rows=1, cols=3, subplot_titles=titles, horizontal_spacing=0.06)
    for col, probe in enumerate(PHASOR_PROBES, start=1):
        points = x * np.exp(-2j * np.pi * probe * n / PHASOR_SR)
        center = points.mean()
        fig.add_trace(
            go.Scatter(
                x=points.real,
                y=points.imag,
                mode="lines+markers",
                name="signal times phasor",
                marker={"size": 5, "color": n, "colorscale": "Viridis"},
                line={"width": 1, "color": "lightgray"},
                showlegend=col == 1,
            ),
            row=1,
            col=col,
        )
        fig.add_trace(
            go.Scatter(
                x=[center.real],
                y=[center.imag],
                mode="markers",
                name="center of mass",
                marker={"size": 14, "symbol": "x", "color": "crimson"},
                showlegend=col == 1,
            ),
            row=1,
            col=col,
        )
        fig.update_xaxes(range=[-1.2, 1.2], title_text="real", row=1, col=col)
        fig.update_yaxes(
            range=[-1.2, 1.2],
            scaleanchor=f"x{col}" if col > 1 else "x",
            title_text="imaginary" if col == 1 else None,
            row=1,
            col=col,
        )
    fig.update_layout(template="plotly_white", width=1200, height=480, legend={"y": -0.2})
    return fig


@dataclass(frozen=True)
class FigureSpec:
    builder: Callable[[int], go.Figure]
    doc: str  # folder name under docs/figures/


FIGURES: dict[str, FigureSpec] = {
    "aliasing-fold": FigureSpec(aliasing_fold, "01-sampling-and-aliasing"),
    "phasor-sum": FigureSpec(phasor_sum, "02-dft-fft-and-phasors"),
}
