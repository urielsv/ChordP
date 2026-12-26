"""The constant-Q transform (chapter 08), and the debugger's CQT views."""

from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from chordp.dsp.cqt import (
    KERNEL_THRESHOLD,
    Cqt,
    CqtConfig,
    analysis_kernel,
    cqt_frequencies,
    cqt_window_lengths,
)
from chordp.dsp.stft import ComplexArray, RealArray, StftConfig
from chordp.synth.chord import render_chord
from chordp.synth.strings import midi_to_hz
from debugger.analysis import SPECTROGRAM_RANGE_DB, AbMetrics, ab_metrics, magnitude_db
from debugger.composition.cqt import ORACLE_CQT, OUR_CQT
from debugger.composition.stft import OUR_STFT
from debugger.figures.common import (
    FigureSpec,
    difference_figure,
    heatmap,
    stft_axes,
    surface_figure,
)
from debugger.settings import SAMPLE_RATE, Settings, to_chord_config

DOC = "08-constant-q-transform"

# The open strings by name, then the A of each octave above.
NOTE_TICKS = {
    "C2": 36, "E2": 40, "A2": 45, "D3": 50, "G3": 55, "B3": 59, "E4": 64,
    "A4": 69, "A5": 81, "A6": 93, "A7": 105, "A8": 117,
}  # fmt: skip

# At 48 bins per octave and the default hop, the bins up to here are just under the waterfall's
# cap. A wider band would be pooled, and two neighbouring bins drawn as one.
CQT_WATERFALL_MAX_HZ = 1500.0


def _note_axis() -> dict[str, Any]:
    """A logarithmic frequency axis with note names. Equal distances are equal intervals."""
    return {
        "type": "log",
        "tickvals": [midi_to_hz(midi) for midi in NOTE_TICKS.values()],
        "ticktext": list(NOTE_TICKS),
        "title": {"text": "note (log frequency)"},
    }


def _cqt_axes(spec: ComplexArray, sr: int, config: CqtConfig) -> tuple[RealArray, RealArray]:
    """Frame times (s) and bin frequencies (Hz)."""
    return np.arange(spec.shape[1]) * config.hop_length / sr, cqt_frequencies(sr, config)


def _peak_db(spec: ComplexArray) -> RealArray:
    return magnitude_db(spec, ref=float(np.abs(spec).max()) or 1.0)


def cqt_figure(y: RealArray, sr: int, cqt_impl: Cqt, config: CqtConfig) -> go.Figure:
    """The CQT in dB over time and notes. `cqt_impl` is injected.

    Outside the dotted lines a window hangs over an edge of the clip, so levels read low there.
    """
    spec = cqt_impl(y, sr, config)
    times, freqs = _cqt_axes(spec, sr, config)
    fig = go.Figure(
        heatmap(
            _peak_db(spec),
            times,
            freqs,
            zmin=-SPECTROGRAM_RANGE_DB,
            zmax=0.0,
            colorbar={"title": "dB"},
            name="CQT",
        )
    )
    half_window = cqt_window_lengths(sr, config) / (2.0 * sr)
    for x in (half_window, len(y) / sr - half_window):
        fig.add_trace(
            go.Scatter(
                x=x,
                y=freqs,
                mode="lines",
                line={"color": "white", "dash": "dot", "width": 1.5},
                hoverinfo="skip",
            )
        )
    fig.update_yaxes(**_note_axis())
    # Fixed to the clip: for a short clip the lines would stretch the axis.
    fig.update_xaxes(title_text="time (s)", range=[0.0, len(y) / sr])
    fig.update_layout(template="plotly_white", height=550, showlegend=False, margin={"t": 20})
    return fig


def cqt_ab_figure(
    y: RealArray, sr: int, a: Cqt, b: Cqt, config: CqtConfig, names: tuple[str, str]
) -> tuple[go.Figure, AbMetrics]:
    """Two CQTs and their difference in dB below the second one's peak, plus the metrics."""
    spec_a, spec_b = a(y, sr, config), b(y, sr, config)
    times, freqs = _cqt_axes(spec_b, sr, config)
    fig = difference_figure(spec_a, spec_b, times, freqs, names)
    fig.update_yaxes(**_note_axis())
    return fig, ab_metrics(spec_a, spec_b)


def cqt_waterfall_figure(y: RealArray, sr: int, cqt_impl: Cqt, config: CqtConfig) -> go.Figure:
    """The CQT up to `CQT_WATERFALL_MAX_HZ` as a 3D surface: time by note by dB."""
    spec = cqt_impl(y, sr, config)
    times, freqs = _cqt_axes(spec, sr, config)
    keep = freqs <= CQT_WATERFALL_MAX_HZ
    fig = surface_figure(_peak_db(spec)[keep], times, freqs[keep])
    # Further back and higher than the STFT's camera: the log axis brings the low notes forward.
    camera = {"eye": {"x": -0.9, "y": -2.1, "z": 1.5}}
    # Low notes at the back, as in the STFT's waterfall.
    axis = _note_axis() | {"autorange": "reversed"}
    fig.update_layout(scene_yaxis=axis, scene_camera=camera)
    return fig


# --- Figures of chapter 08 ---


def _default_chord(seed: int) -> RealArray:
    y, _ = render_chord(to_chord_config(Settings()), sr=SAMPLE_RATE, seed=seed)
    return y


def cqt_ab(seed: int) -> go.Figure:
    """Our fast CQT, librosa's and their difference. The seed picks the phases of the strings."""
    names = ("ours (kernel)", "librosa")
    y = _default_chord(seed)
    fig, _ = cqt_ab_figure(y, SAMPLE_RATE, OUR_CQT, ORACLE_CQT, CqtConfig(), names)
    fig.update_layout(width=1100)
    return fig


def cqt_waterfall(seed: int) -> go.Figure:
    """The default chord's CQT as a 3D waterfall."""
    fig = cqt_waterfall_figure(_default_chord(seed), SAMPLE_RATE, OUR_CQT, CqtConfig())
    fig.update_layout(width=1100)
    return fig


def cqt_vs_stft(seed: int) -> go.Figure:
    """The same chord through the STFT and the CQT, on the same note axis."""
    y = _default_chord(seed)
    cqt_config, stft_config = CqtConfig(), StftConfig()
    stft_spec = OUR_STFT(y, SAMPLE_RATE, stft_config)
    cqt_spec = OUR_CQT(y, SAMPLE_RATE, cqt_config)
    stft_times, stft_freqs = stft_axes(stft_spec, SAMPLE_RATE, stft_config)
    cqt_times, cqt_freqs = _cqt_axes(cqt_spec, SAMPLE_RATE, cqt_config)
    views = (
        ("STFT", stft_spec[1:], stft_times, stft_freqs[1:]),  # a log axis has no place for 0 Hz
        ("CQT", cqt_spec, cqt_times, cqt_freqs),
    )
    titles = (
        f"STFT: bins every {SAMPLE_RATE / stft_config.n_fft:.1f} Hz",
        f"CQT: {cqt_config.bins_per_octave} bins per octave",
    )
    fig = make_subplots(rows=1, cols=2, subplot_titles=titles, shared_yaxes=True)
    for col, (name, spec, times, freqs) in enumerate(views, start=1):
        trace = heatmap(
            _peak_db(spec),
            times,
            freqs,
            zmin=-SPECTROGRAM_RANGE_DB,
            zmax=0.0,
            colorbar={"title": "dB"},
            name=name,
        )
        trace.showscale = col == 2
        fig.add_trace(trace, row=1, col=col)
        fig.update_xaxes(title_text="time (s)", row=1, col=col)
    fig.update_yaxes(**_note_axis(), range=np.log10([midi_to_hz(36), 1500.0]).tolist())
    fig.update_yaxes(title_text=None, col=2)
    fig.update_layout(template="plotly_white", width=1300, height=550)
    return fig


def cqt_kernels(seed: int) -> go.Figure:
    """The windowed phasors of three E's, and their spectra.

    Left: each octave up halves the window, which always holds Q = 51.4 cycles. Right: on a
    logarithmic axis the three peaks have the same width, and the fast version keeps only what
    is above the dashed line. Deterministic; the seed is unused.
    """
    del seed
    sr, config = SAMPLE_RATE, CqtConfig()
    freqs, lengths = cqt_frequencies(sr, config), cqt_window_lengths(sr, config)
    notes = {"E2": 12, "E3": 48, "E4": 84}  # bins: C2 is bin 0, and a semitone is 3 bins
    n_fft = 2**17  # much longer than the windows, to draw a smooth spectrum
    grid = np.arange(n_fft // 2 + 1) * sr / n_fft
    shown = (grid >= 60.0) & (grid <= 450.0)
    titles = (
        "windowed phasor (real part)",
        "its spectrum (the fast version keeps what is above the dashed line)",
    )
    fig = make_subplots(rows=1, cols=2, subplot_titles=titles)
    colors = ("#636efa", "#ef553b", "#00a37a")
    for row, ((note, k), color) in enumerate(zip(notes.items(), colors, strict=True)):
        length = int(lengths[k])
        kernel = analysis_kernel(freqs[k], length, sr, config.window)
        t = (np.arange(length) - length // 2) / sr
        fig.add_trace(
            go.Scatter(
                x=t,
                y=kernel.real / np.abs(kernel).max() - 2.5 * row,  # one above the other
                name=f"{note}, {freqs[k]:.0f} Hz: {length / sr * 1000:.0f} ms",
                line={"color": color, "width": 1},
            ),
            row=1,
            col=1,
        )
        spectrum = np.abs(np.fft.fft(kernel.conj(), n_fft))[: len(grid)][shown]
        fig.add_trace(
            go.Scatter(
                x=grid[shown],
                y=np.maximum(20.0 * np.log10(spectrum), -100.0),
                name=note,
                line={"color": color, "width": 1.5},
                showlegend=False,
            ),
            row=1,
            col=2,
        )
    fig.add_hline(
        y=20.0 * np.log10(KERNEL_THRESHOLD),
        line_dash="dash",
        line_color="gray",
        row=1,  # pyright: ignore[reportArgumentType]
        col=2,  # pyright: ignore[reportArgumentType]
    )
    fig.update_xaxes(title_text="time from the middle of the frame (s)", row=1, col=1)
    fig.update_yaxes(showticklabels=False, row=1, col=1)
    ticks = {n: midi_to_hz(NOTE_TICKS[n]) for n in ("E2", "A2", "D3", "G3", "E4")}
    ticks["E3"] = midi_to_hz(52)
    fig.update_xaxes(
        type="log",
        tickvals=list(ticks.values()),
        ticktext=list(ticks),
        title_text="note (log frequency)",
        row=1,
        col=2,
    )
    fig.update_yaxes(title_text="dB below the peak", range=[-100, 5], row=1, col=2)
    fig.update_layout(template="plotly_white", width=1300, height=500, legend={"y": -0.2})
    fig.update_layout(legend_orientation="h")
    return fig


FIGURES: dict[str, FigureSpec] = {
    "cqt-kernels": FigureSpec(cqt_kernels, DOC),
    "cqt-vs-stft": FigureSpec(cqt_vs_stft, DOC),
    "cqt-ab": FigureSpec(cqt_ab, DOC),
    "cqt-waterfall": FigureSpec(cqt_waterfall, DOC),
}
