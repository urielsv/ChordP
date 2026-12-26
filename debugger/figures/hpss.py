"""Harmonic/percussive separation (chapter 10), and the debugger's HPSS view."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from chordp.dsp.hpss import HpssConfig, HpssParts
from chordp.dsp.stft import ComplexArray, RealArray, StftConfig
from chordp.synth.chord import ChordConfig, render_chord
from debugger.analysis import SPECTROGRAM_RANGE_DB, magnitude_db
from debugger.composition.hpss import OUR_HPSS
from debugger.composition.stft import OUR_STFT
from debugger.figures.common import FigureSpec, heatmap, stft_axes
from debugger.settings import PRESETS, SAMPLE_RATE

DOC = "10-median-filters-and-hpss"

CLICK_TIMES = (0.25, 0.6, 0.95, 1.3, 1.65)  # s
CLICK_LEN = 0.01  # s
SHOWN_MAX_HZ = 6000.0


def chord_and_clicks(seed: int) -> tuple[RealArray, RealArray]:
    """A held C major and five 10 ms noise bursts, apart: something to separate, with the truth.

    Returns (tones, clicks); the clip is their sum.
    """
    config = ChordConfig(positions=PRESETS["C major"], strum_ms=0.0)
    tones, _ = render_chord(config, sr=SAMPLE_RATE, seed=seed)
    rng = np.random.default_rng(seed)
    clicks = np.zeros_like(tones)
    length = round(CLICK_LEN * SAMPLE_RATE)
    decay = np.exp(-np.arange(length) / (length / 5))
    for t in CLICK_TIMES:
        start = round(t * SAMPLE_RATE)
        clicks[start : start + length] += 0.5 * rng.standard_normal(length) * decay
    return tones, clicks


def spectrogram_rows(
    specs: list[tuple[str, ComplexArray]], sr: int, config: StftConfig, ref: float
) -> go.Figure:
    """STFTs one over the other, on a shared time axis and one dB scale below `ref`."""
    fig = make_subplots(
        rows=len(specs),
        cols=1,
        shared_xaxes=True,
        subplot_titles=[name for name, _ in specs],
        vertical_spacing=0.08,
    )
    for row, (name, spec) in enumerate(specs, start=1):
        times, freqs = stft_axes(spec, sr, config)
        keep = freqs <= SHOWN_MAX_HZ  # the rows above are never drawn, so they are not sent
        fig.add_trace(
            heatmap(
                magnitude_db(spec[keep], ref),
                times,
                freqs[keep],
                zmin=-SPECTROGRAM_RANGE_DB,
                zmax=0.0,
                colorbar={"title": "dB"},
                name=name,
            ),
            row=row,
            col=1,
        )
        fig.update_yaxes(title_text="frequency (Hz)", range=[0, SHOWN_MAX_HZ], row=row, col=1)
    fig.update_xaxes(title_text="time (s)", row=len(specs), col=1)
    fig.update_layout(
        template="plotly_white", height=300 * len(specs), showlegend=False, margin={"t": 40}
    )
    return fig


def parts_figure(spec: ComplexArray, parts: HpssParts, sr: int, config: StftConfig) -> go.Figure:
    """The harmonic and percussive spectrograms, in dB below the peak of the input `spec`."""
    ref = float(np.abs(spec).max()) or 1.0
    rows = [("harmonic part", parts.harmonic), ("percussive part", parts.percussive)]
    return spectrogram_rows(rows, sr, config, ref)


def hpss_parts(seed: int) -> go.Figure:
    """Chapter 10: a chord with clicks and its two parts at the default config."""
    tones, clicks = chord_and_clicks(seed)
    config = StftConfig()
    spec = OUR_STFT(tones + clicks, SAMPLE_RATE, config)
    parts = OUR_HPSS(spec, SAMPLE_RATE, HpssConfig())
    rows = [
        ("input: chord and clicks", spec),
        ("harmonic part", parts.harmonic),
        ("percussive part", parts.percussive),
    ]
    fig = spectrogram_rows(rows, SAMPLE_RATE, config, float(np.abs(spec).max()) or 1.0)
    fig.update_layout(width=1100)
    return fig


KERNEL_SIZES = (5, 17, 61)


def hpss_kernel_sizes(seed: int) -> go.Figure:
    """Chapter 10: both parts of the same clip as both kernels grow together."""
    tones, clicks = chord_and_clicks(seed)
    config = StftConfig()
    spec = OUR_STFT(tones + clicks, SAMPLE_RATE, config)
    ref = float(np.abs(spec).max()) or 1.0
    titles = [f"{part}, kernels of {k}" for part in HpssParts._fields for k in KERNEL_SIZES]
    fig = make_subplots(
        rows=2,
        cols=len(KERNEL_SIZES),
        subplot_titles=titles,
        shared_xaxes=True,
        shared_yaxes=True,
        vertical_spacing=0.1,
        horizontal_spacing=0.03,
    )
    for col, size in enumerate(KERNEL_SIZES, start=1):
        parts = OUR_HPSS(spec, SAMPLE_RATE, HpssConfig(size, size))
        for row, part in enumerate(parts, start=1):
            times, freqs = stft_axes(part, SAMPLE_RATE, config)
            shown = freqs <= 3000.0
            fig.add_trace(
                heatmap(
                    magnitude_db(part[shown], ref),
                    times,
                    freqs[shown],
                    zmin=-SPECTROGRAM_RANGE_DB,
                    zmax=0.0,
                    colorbar={"title": "dB"},
                    name=titles[(row - 1) * len(KERNEL_SIZES) + col - 1],
                ),
                row=row,
                col=col,
            )
            fig.update_xaxes(title_text="time (s)" if row == 2 else None, row=row, col=col)
            fig.update_yaxes(title_text="frequency (Hz)" if col == 1 else None, row=row, col=col)
    fig.update_layout(template="plotly_white", width=1300, height=750, showlegend=False)
    return fig


FIGURES: dict[str, FigureSpec] = {
    "hpss-parts": FigureSpec(hpss_parts, DOC),
    "hpss-kernel-sizes": FigureSpec(hpss_kernel_sizes, DOC),
}
