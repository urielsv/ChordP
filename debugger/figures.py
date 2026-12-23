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


@dataclass(frozen=True)
class FigureSpec:
    builder: Callable[[int], go.Figure]
    doc: str  # folder name under docs/figures/


FIGURES: dict[str, FigureSpec] = {
    "aliasing-fold": FigureSpec(aliasing_fold, "01-sampling-and-aliasing"),
}
