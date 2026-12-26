"""String physics and Karplus-Strong (chapter 07)."""

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from debugger.figures.common import FigureSpec

KS_DOC = "07-string-physics-and-karplus-strong"
KS_MIDI_RANGE = range(40, 89)  # E2 to E6, one note per semitone
KS_SR = 44100


def _load_example(doc: str, name: str) -> ModuleType:
    """Import `docs/learn/<doc>/examples/<name>.py`; doc folders are not importable packages."""
    path = Path(__file__).resolve().parents[2] / "docs" / "learn" / doc / "examples" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{doc}_{name}".replace("-", "_"), path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ks_pitch_error(seed: int) -> go.Figure:
    """Pitch error in cents of Karplus-Strong tuned with an integer or a fractional delay.

    Each point is one note (B = 0) whose f0 is measured with a zero-padded FFT. The seed picks
    the noise burst that excites the string.
    """
    measure = _load_example(KS_DOC, "measure")
    midi = np.array(KS_MIDI_RANGE)
    f0 = 440.0 * 2.0 ** ((midi - 69) / 12.0)
    integer = [
        measure.pitch_error_cents(float(f), sr=KS_SR, fractional=False, seed=seed) for f in f0
    ]
    fractional = [
        measure.pitch_error_cents(float(f), sr=KS_SR, fractional=True, seed=seed) for f in f0
    ]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Integer and fractional delay, in cents",
            "Fractional delay alone, in millicents (1/1000 cent)",
        ),
    )
    fig.add_trace(
        go.Scatter(x=f0, y=integer, mode="lines+markers", name="integer delay"), row=1, col=1
    )
    fig.add_trace(
        go.Scatter(x=f0, y=fractional, mode="lines+markers", name="fractional delay"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=f0,
            y=np.array(fractional) * 1000.0,
            mode="lines+markers",
            name="fractional delay (millicents)",
        ),
        row=1,
        col=2,
    )
    fig.update_xaxes(title_text="target f0 (Hz)", type="log", row=1, col=1)
    fig.update_xaxes(title_text="target f0 (Hz)", type="log", row=1, col=2)
    fig.update_yaxes(title_text="measured minus target (cents)", row=1, col=1)
    fig.update_yaxes(title_text="measured minus target (millicents)", row=1, col=2)
    fig.update_layout(template="plotly_white", width=1100, height=450, legend={"y": -0.25})
    return fig


FIGURES: dict[str, FigureSpec] = {
    "ks-pitch-error": FigureSpec(ks_pitch_error, KS_DOC),
}
