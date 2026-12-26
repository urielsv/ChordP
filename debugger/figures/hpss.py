"""Harmonic/percussive separation (chapter 10), and the debugger's HPSS view."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from chordp.dsp.hpss import HpssConfig, HpssParts
from chordp.dsp.median import median_filter
from chordp.dsp.stft import ComplexArray, RealArray, StftConfig
from chordp.dsp.windows import get_window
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


BEND_START = 0.9  # s
BEND_LEN = 0.2  # s. A whole step in 0.2 s is 10 semitones per second.
BEND_NOTE_HZ = 196.0  # G3, the open third string
BEND_PARTIALS = 20


def bent_note() -> RealArray:
    """2 s of one note that is bent up a whole step at 0.9 s. Partial n has amplitude 1/n."""
    t = np.arange(2 * SAMPLE_RATE) / SAMPLE_RATE
    semitones = 2.0 * np.clip((t - BEND_START) / BEND_LEN, 0.0, 1.0)
    phase = 2 * np.pi * np.cumsum(BEND_NOTE_HZ * 2.0 ** (semitones / 12.0)) / SAMPLE_RATE
    y = sum(np.sin(n * phase) / n for n in range(1, BEND_PARTIALS + 1))
    return 0.3 * np.asarray(y, dtype=np.float64)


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


def median_vs_mean(seed: int) -> go.Figure:
    """Chapter 10: one bin over time, a steady partial with three clicks, under both filters.

    The seed picks the small ripple of the partial.
    """
    size = 9
    rng = np.random.default_rng(seed)
    x = 4.0 + 0.3 * rng.standard_normal(80)
    x[[15, 40, 41]] = 20.0
    x[60:] += 6.0  # a second note starts
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(x, size // 2, mode="symmetric"), size)
    rows = (
        ("the bin", x),
        (f"mean of {size}", windows.mean(axis=1)),
        (f"median of {size}", median_filter(x, size, axis=0)),
    )
    fig = go.Figure([go.Scatter(y=y, name=name, mode="lines") for name, y in rows])
    fig.update_layout(
        template="plotly_white",
        width=1100,
        height=400,
        xaxis_title="frame",
        yaxis_title="magnitude",
        margin={"t": 30},
    )
    return fig


WINDOW_POWER_HOPS = (512, 1024, 1792, 2000)


def window_power(seed: int) -> go.Figure:
    """Chapter 10: the sum of squared Hann windows of 2048 samples, at four hops.

    Deterministic; the seed is unused.
    """
    del seed
    n_fft = 2048
    squared = get_window("hann", n_fft) ** 2
    fig = go.Figure()
    for hop in WINDOW_POWER_HOPS:
        total = np.zeros(4 * n_fft + n_fft)
        for start in range(0, 4 * n_fft, hop):
            total[start : start + n_fft] += squared
        shown = slice(n_fft, 3 * n_fft)  # away from the first and last frames
        fig.add_trace(
            go.Scatter(x=np.arange(2 * n_fft), y=total[shown], name=f"hop {hop}", mode="lines")
        )
    fig.update_yaxes(title_text="sum of squared windows (log scale)", type="log")
    fig.update_xaxes(title_text="sample")
    fig.update_layout(template="plotly_white", width=1100, height=450, margin={"t": 30})
    return fig


def hpss_bend(seed: int) -> go.Figure:
    """Chapter 10: a note bent a whole step, and its two parts. The seed is unused."""
    del seed
    config = StftConfig()
    spec = OUR_STFT(bent_note(), SAMPLE_RATE, config)
    parts = OUR_HPSS(spec, SAMPLE_RATE, HpssConfig())
    rows = [
        ("G3 bent up a whole step at 0.9 s", spec),
        ("harmonic part", parts.harmonic),
        ("percussive part", parts.percussive),
    ]
    fig = spectrogram_rows(rows, SAMPLE_RATE, config, float(np.abs(spec).max()) or 1.0)
    fig.update_yaxes(range=[0, 4500])
    fig.update_layout(width=1100)
    return fig


FIGURES: dict[str, FigureSpec] = {
    "hpss-median-vs-mean": FigureSpec(median_vs_mean, DOC),
    "hpss-window-power": FigureSpec(window_power, DOC),
    "hpss-bend": FigureSpec(hpss_bend, DOC),
    "hpss-parts": FigureSpec(hpss_parts, DOC),
    "hpss-kernel-sizes": FigureSpec(hpss_kernel_sizes, DOC),
}
