"""Figure builders: a seed in, a Plotly figure out. Shared by doc figures and the debugger."""

import importlib.util
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np
import numpy.typing as npt
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from chordp.dsp.stft import ComplexArray, RealArray, Stft, StftConfig, stft
from chordp.dsp.windows import WINDOW_NAMES, get_window
from chordp.synth.chord import render_chord
from chordp.synth.signals import alias_frequency, sine, sum_of_sines
from debugger.analysis import (
    MAX_WATERFALL_CELLS,
    SPECTROGRAM_RANGE_DB,
    AbMetrics,
    ab_metrics,
    downsample_heatmap,
    downsample_waveform,
    helix,
    magnitude_db,
)
from debugger.composition import ORACLE_STFT, OUR_STFT
from debugger.settings import SAMPLE_RATE, Settings, to_chord_config, to_stft_config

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


# --- Windows and spectral leakage (doc 03) ---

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


KS_DOC = "05-string-physics-and-karplus-strong"
KS_MIDI_RANGE = range(40, 89)  # E2 to E6, one note per semitone
KS_SR = 44100


def _load_example(doc: str, name: str) -> ModuleType:
    """Import `docs/learn/<doc>/examples/<name>.py`; doc folders are not importable packages."""
    path = (
        Path(__file__).resolve().parent.parent / "docs" / "learn" / doc / "examples" / f"{name}.py"
    )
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


# --- STFT, framing and the time-frequency trade-off (doc 04) ---

FRAMING_SIGNAL_LEN = 1024  # samples
FRAMING_N_FFT = 256
FRAMING_HOP = 64


def stft_framing(seed: int) -> go.Figure:
    """Where each frame sits with and without `center`, and how Hann frames add up at three hops.

    Deterministic; the seed is unused.
    """
    del seed
    n, n_fft, hop = FRAMING_SIGNAL_LEN, FRAMING_N_FFT, FRAMING_HOP
    titles = (
        "center=False: frames start at 0",
        "center=True: n_fft // 2 zeros on each side",
        "Sum of overlapping Hann windows",
    )
    fig = make_subplots(rows=1, cols=3, subplot_titles=titles, horizontal_spacing=0.07)
    for col, center in enumerate((False, True), start=1):
        pad = n_fft // 2 if center else 0
        n_frames = 1 + (n + 2 * pad - n_fft) // hop
        for m in range(n_frames):
            start = m * hop - pad
            fig.add_trace(
                go.Scatter(
                    x=[start, start + n_fft],
                    y=[m, m],
                    mode="lines",
                    line={"width": 3, "color": "#636efa"},
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=1,
                col=col,
            )
        fig.add_vrect(
            x0=0,
            x1=n,
            fillcolor="lightgray",
            opacity=0.35,
            line_width=0,
            row=1,  # pyright: ignore[reportArgumentType]
            col=col,  # pyright: ignore[reportArgumentType]
        )
        fig.update_xaxes(title_text="sample (gray: the signal)", row=1, col=col)
        fig.update_yaxes(title_text="frame m" if col == 1 else None, row=1, col=col)
    w = get_window("hann", n_fft)
    t = np.arange(4 * n_fft)
    for hop_size, label in (
        (n_fft // 2, "hop = N/2"),
        (n_fft // 4, "hop = N/4"),
        (n_fft, "hop = N"),
    ):
        total = np.zeros(len(t))
        for start in range(0, len(t) - n_fft + 1, hop_size):
            total[start : start + n_fft] += w
        fig.add_trace(go.Scatter(x=t, y=total, name=label, mode="lines"), row=1, col=3)
    fig.update_xaxes(title_text="sample", row=1, col=3)
    fig.update_yaxes(title_text="sum of windows", row=1, col=3)
    fig.update_layout(template="plotly_white", width=1300, height=450, legend={"y": -0.25})
    return fig


TF_SR = 8000  # Hz
TF_DURATION = 1.0  # s
TF_TONES = (220.0, 233.08)  # Hz. A3 and A#3, 13 Hz apart.
TF_BURST_HZ = 2000.0
TF_BURST_AT = 0.5  # s
TF_BURST_LEN = 0.01  # s
TF_N_FFTS = (256, 1024, 4096)
TF_SLICE_AT = 0.25  # s. A moment with only the two tones sounding.
TF_RANGE_DB = 80.0


def time_frequency_clip(seed: int) -> npt.NDArray[np.float64]:
    """Two close tones, a 10 ms burst of 2 kHz at 0.5 s, and a quiet seeded noise floor."""
    rng = np.random.default_rng(seed)
    y = sum_of_sines(TF_TONES, [1.0, 1.0], sr=TF_SR, duration=TF_DURATION)
    start = round(TF_BURST_AT * TF_SR)
    length = round(TF_BURST_LEN * TF_SR)
    burst = sine(TF_BURST_HZ, sr=TF_SR, duration=TF_BURST_LEN) * get_window("hann", length)
    y[start : start + length] += 4.0 * burst
    return y + 1e-4 * rng.standard_normal(len(y))


def time_frequency_tradeoff(seed: int) -> go.Figure:
    """The same clip at three `n_fft`: the burst smears in time, the two tones merge in frequency.

    Top row: spectrograms in dB. Bottom row: one frame at 0.25 s, zoomed on the two tones.
    The seed picks the noise floor.
    """
    y = time_frequency_clip(seed)
    titles = [f"n_fft = {n} ({n / TF_SR * 1000:.0f} ms)" for n in TF_N_FFTS] + [""] * len(TF_N_FFTS)
    fig = make_subplots(rows=2, cols=len(TF_N_FFTS), subplot_titles=titles, vertical_spacing=0.17)
    for col, n_fft in enumerate(TF_N_FFTS, start=1):
        config = StftConfig(n_fft=n_fft)
        mag = np.abs(stft(y, TF_SR, config))
        db = 20.0 * np.log10(np.maximum(mag, 1e-12) / mag.max())
        times = np.arange(mag.shape[1]) * config.hop / TF_SR
        freqs = np.arange(mag.shape[0]) * TF_SR / n_fft
        shown = freqs <= 2500.0
        fig.add_trace(
            go.Heatmap(
                x=times,
                y=freqs[shown],
                z=np.maximum(db[shown], -TF_RANGE_DB),
                zmin=-TF_RANGE_DB,
                zmax=0.0,
                colorscale="Viridis",
                showscale=col == len(TF_N_FFTS),
                colorbar={"title": "dB", "len": 0.4, "y": 0.85},
            ),
            row=1,
            col=col,
        )
        frame = round(TF_SLICE_AT * TF_SR / config.hop)
        zoom = (freqs >= 150.0) & (freqs <= 300.0)
        fig.add_trace(
            go.Scatter(
                x=freqs[zoom],
                y=np.maximum(db[zoom, frame], -TF_RANGE_DB),
                mode="lines+markers",
                marker={"size": 4},
                showlegend=False,
            ),
            row=2,
            col=col,
        )
        for tone in TF_TONES:
            fig.add_vline(
                x=tone,
                line_dash="dot",
                line_color="crimson",
                row=2,  # pyright: ignore[reportArgumentType]
                col=col,  # pyright: ignore[reportArgumentType]
            )
        fig.update_xaxes(title_text="time (s)", row=1, col=col)
        fig.update_yaxes(title_text="frequency (Hz)" if col == 1 else None, row=1, col=col)
        fig.update_xaxes(title_text="frequency (Hz)", row=2, col=col)
        fig.update_yaxes(
            title_text="dB below the peak" if col == 1 else None,
            range=[-TF_RANGE_DB, 3],
            row=2,
            col=col,
        )
    fig.update_layout(template="plotly_white", width=1300, height=800)
    return fig


# --- The debugger's views (issue #29) ---


def _stft_axes(spec: ComplexArray, sr: int, config: StftConfig) -> tuple[RealArray, RealArray]:
    """Frame times (s) and bin frequencies (Hz) of an STFT made with `center=True`."""
    times = np.arange(spec.shape[1]) * config.hop / sr
    freqs = np.arange(spec.shape[0]) * sr / config.n_fft
    return times, freqs


def _heatmap(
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


def clip_figure(y: RealArray, sr: int, stft_impl: Stft, config: StftConfig) -> go.Figure:
    """Waveform over spectrogram in one figure. The rows share the time axis, so zoom is linked.

    `stft_impl` is injected; this function does not know which implementation it got.
    """
    spec = stft_impl(y, sr, config)
    mag = np.abs(spec)
    db = magnitude_db(spec, ref=float(mag.max()) or 1.0)
    times, freqs = _stft_axes(spec, sr, config)
    t, wave = downsample_waveform(np.arange(len(y)) / sr, y)

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.3, 0.7], vertical_spacing=0.04
    )
    fig.add_trace(go.Scattergl(x=t, y=wave, mode="lines", name="waveform"), row=1, col=1)
    fig.add_trace(
        _heatmap(
            db,
            times,
            freqs,
            zmin=-SPECTROGRAM_RANGE_DB,
            zmax=0.0,
            colorbar={"title": "dB", "len": 0.65, "y": 0.35},
            name="spectrogram",
        ),
        row=2,
        col=1,
    )
    fig.update_yaxes(title_text="amplitude", row=1, col=1)
    fig.update_yaxes(title_text="frequency (Hz)", range=[0, 6000], row=2, col=1)
    fig.update_xaxes(title_text="time (s)", row=2, col=1)
    fig.update_layout(template="plotly_white", height=650, showlegend=False, margin={"t": 20})
    return fig


def ab_figure(
    y: RealArray, sr: int, ours: Stft, oracle: Stft, config: StftConfig
) -> tuple[go.Figure, AbMetrics]:
    """Our STFT, the oracle's and their difference in dB on one time axis, plus the metrics.

    Both implementations are injected. dB values are relative to the oracle's peak magnitude, so
    the difference panel reads as "error this many dB below the loudest bin".
    """
    a = ours(y, sr, config)
    b = oracle(y, sr, config)
    metrics = ab_metrics(a, b)
    ref = float(np.abs(b).max()) or 1.0
    times, freqs = _stft_axes(b, sr, config)
    diff_db = magnitude_db(a - b, ref)
    diff_lo, diff_hi = float(diff_db.min()), float(diff_db.max())
    panels = (
        ("ours", magnitude_db(a, ref), -SPECTROGRAM_RANGE_DB, 0.0),
        ("oracle", magnitude_db(b, ref), -SPECTROGRAM_RANGE_DB, 0.0),
        ("difference |ours - oracle| (own colour scale)", diff_db, diff_lo, diff_hi),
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
            _heatmap(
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
        fig.update_yaxes(title_text="frequency (Hz)", range=[0, 6000], row=row, col=1)
    fig.update_xaxes(title_text="time (s)", row=3, col=1)
    fig.update_layout(template="plotly_white", height=900, showlegend=False, margin={"t": 40})
    return fig, metrics


def stft_ab(seed: int) -> go.Figure:
    """Doc 04: our STFT, librosa's and their difference for the default chord at the default config.

    The seed picks the string phases of the chord. The implementations come from the composition
    root (`debugger.composition`), so this builder never names librosa.
    """
    settings = Settings(seed=seed)
    y, _ = render_chord(to_chord_config(settings), sr=SAMPLE_RATE, seed=seed)
    fig, _ = ab_figure(y, SAMPLE_RATE, OUR_STFT, ORACLE_STFT, to_stft_config(settings))
    fig.update_layout(width=1100)
    return fig


# The chord's partials sit below 2 kHz. A wider band would pool more bins into each row of
# the surface and merge neighbouring partials into one ridge.
WATERFALL_MAX_HZ = 2000.0


def waterfall_figure(y: RealArray, sr: int, stft_impl: Stft, config: StftConfig) -> go.Figure:
    """The STFT magnitude in dB as a 3D surface: time (x) by frequency (y) by dB (z).

    Time is on x so that `debugger.sync` can drive the scene's time axis from the 2D views. The
    surface is cut at `WATERFALL_MAX_HZ` and max-pooled to `MAX_WATERFALL_CELLS`.
    """
    spec = stft_impl(y, sr, config)
    db = magnitude_db(spec, ref=float(np.abs(spec).max()) or 1.0)
    times, freqs = _stft_axes(spec, sr, config)
    keep = freqs <= WATERFALL_MAX_HZ
    x, f, z = downsample_heatmap(times, freqs[keep], db[keep], MAX_WATERFALL_CELLS)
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


def stft_waterfall(seed: int) -> go.Figure:
    """Doc 04: the default chord's STFT at the default config as a 3D waterfall."""
    settings = Settings(seed=seed)
    y, _ = render_chord(to_chord_config(settings), sr=SAMPLE_RATE, seed=seed)
    fig = waterfall_figure(y, SAMPLE_RATE, OUR_STFT, to_stft_config(settings))
    fig.update_layout(width=1100)
    return fig


@dataclass(frozen=True)
class FigureSpec:
    builder: Callable[[int], go.Figure]
    doc: str  # folder name under docs/figures/


# --- Phasor helix (doc 02, debugger) ---

HELIX_FREQ_RANGE = (50.0, 1000.0)  # Hz, the slider's span
HELIX_DEFAULT_PROBES = (160.0, 110.0)  # Hz. Doc figure: a miss, then the tone's frequency.
HELIX_DOC_TONE = 110.0  # Hz, amplitude 1
HELIX_DOC_SR = 8000  # Hz. 50 samples per turn of the 160 Hz probe.
HELIX_DOC_NOTE = "A2"  # the note name of HELIX_DOC_TONE
HELIX_DOC_DURATION = 0.5  # s


def _helix_traces(y: RealArray, sr: int, f: float) -> tuple[list[go.Scatter3d], float]:
    """The three traces of a helix scene and the center of mass magnitude."""
    h = helix(y, sr, f)
    t_end = float(h.t[-1])  # the end of the drawn excerpt
    traces = [
        go.Scatter3d(
            x=h.t,
            y=h.re,
            z=h.im,
            mode="lines",
            name="signal times phasor",
            line={"width": 2, "color": h.t, "colorscale": "Viridis"},
        ),
        go.Scatter3d(
            x=[0.0, t_end],
            y=[0.0, 0.0],
            z=[0.0, 0.0],
            mode="lines",
            name="time axis",
            line={"width": 3, "color": "gray"},
        ),
        go.Scatter3d(
            x=[0.0, t_end],
            y=[h.center.real] * 2,
            z=[h.center.imag] * 2,
            mode="lines",
            name="center of mass",
            line={"width": 6, "color": "crimson"},
        ),
    ]
    return traces, h.magnitude


HELIX_SCENE = {
    "xaxis": {"title": "time (s)", "nticks": 6},
    "yaxis": {"title": "Re", "nticks": 4},
    "zaxis": {"title": "Im", "nticks": 4},
    "aspectmode": "manual",
    "aspectratio": {"x": 2, "y": 1, "z": 1},
    # Camera on the -y side, so that time runs left to right as in the 2D views.
    "camera": {"eye": {"x": -0.9, "y": -2.0, "z": 0.9}},
}


def helix_figure(y: RealArray, sr: int, f: float) -> go.Figure:
    """The helix of `y` at `f` Hz in (time, real, imaginary), with its center of mass.

    Time is the x axis of the scene, so the shared time range can drive it. The red line is the
    center of mass held over the whole clip: parallel to the time axis and off it by |X(f)| / N.
    """
    traces, magnitude = _helix_traces(y, sr, f)
    drawn = float(helix(y, sr, f).t[-1])
    excerpt = f" (first {drawn:.2f} s drawn)" if drawn < 0.95 * len(y) / sr else ""
    fig = go.Figure(traces)
    fig.update_layout(
        template="plotly_white",
        title=f"f = {f:g} Hz, |center of mass| = {magnitude:.4f}{excerpt}",
        scene=HELIX_SCENE,
        legend={"y": -0.05},
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
        uirevision="helix",  # keep the camera when the slider moves
    )
    return fig


def _doc_title(f: float, magnitude: float) -> str:
    """What to look for in one panel of the doc figure."""
    if f == HELIX_DOC_TONE:
        verdict = (
            f"{f:g} Hz ({HELIX_DOC_NOTE}): matches the partial,"
            "<br>so the center of mass leaves the axis"
        )
    else:
        verdict = (
            f"{f:g} Hz: between partials (the clip has only {HELIX_DOC_TONE:g} Hz),"
            "<br>so the center of mass stays on the axis"
        )
    return f"{verdict}<br>|X(f)|/N = {magnitude:.3f}"


def phasor_helix(seed: int) -> go.Figure:
    """Doc 02: a 110 Hz tone (A2) seen through a 160 Hz probe, then through a 110 Hz probe.

    The seed picks the tone's phase, which turns the center of mass around the time axis and
    does not change its distance (A/2 = 0.5). The sample rate leaves 25 samples per turn of the
    fastest probe, so every curve is smooth.
    """
    phase = float(np.random.default_rng(seed).uniform(0.0, 2.0 * np.pi))
    y = sine(HELIX_DOC_TONE, sr=HELIX_DOC_SR, duration=HELIX_DOC_DURATION, phase=phase)
    panels = [_helix_traces(y, HELIX_DOC_SR, probe) for probe in HELIX_DEFAULT_PROBES]
    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=tuple(
            _doc_title(probe, magnitude)
            for probe, (_, magnitude) in zip(HELIX_DEFAULT_PROBES, panels, strict=True)
        ),
        horizontal_spacing=0.02,
    )
    # Fixed Re and Im ranges with three ticks each, so tick labels never collide and both panels
    # are read on the same scale.
    unit = {"range": [-1.0, 1.0], "tickvals": [-1, 0, 1]}
    scene = {
        **HELIX_SCENE,
        "yaxis": {**HELIX_SCENE["yaxis"], **unit},
        # No -1 tick on Im: it would sit on top of the -1 tick of Re, at the corner they share.
        "zaxis": {**HELIX_SCENE["zaxis"], "range": [-1.0, 1.0], "tickvals": [0, 1]},
        "camera": {"eye": {"x": -1.3, "y": -3.0, "z": 1.2}},
    }
    for col, (traces, _) in enumerate(panels, start=1):
        for trace in traces:
            fig.add_trace(trace.update(showlegend=col == 1), row=1, col=col)
        domain = {"x": [0.5 * (col - 1), 0.5 * col], "y": [0.0, 0.9]}
        fig.update_layout({"scene" if col == 1 else "scene2": {**scene, "domain": domain}})
    fig.update_layout(
        template="plotly_white",
        width=1300,
        height=640,
        margin={"l": 20, "r": 20, "t": 100, "b": 40},
        legend={"orientation": "h", "y": -0.02, "x": 0.5, "xanchor": "center"},
    )
    return fig


FIGURES: dict[str, FigureSpec] = {
    "aliasing-fold": FigureSpec(aliasing_fold, "01-sampling-and-aliasing"),
    "phasor-sum": FigureSpec(phasor_sum, "02-dft-fft-and-phasors"),
    "phasor-helix": FigureSpec(phasor_helix, "02-dft-fft-and-phasors"),
    "window-shapes-and-spectra": FigureSpec(
        window_shapes_and_spectra, "03-windows-and-spectral-leakage"
    ),
    "periodic-vs-symmetric": FigureSpec(periodic_vs_symmetric, "03-windows-and-spectral-leakage"),
    "off-bin-leakage": FigureSpec(off_bin_leakage, "03-windows-and-spectral-leakage"),
    "ks-pitch-error": FigureSpec(ks_pitch_error, KS_DOC),
    "stft-framing": FigureSpec(stft_framing, "04-time-frequency-uncertainty"),
    "time-frequency-tradeoff": FigureSpec(time_frequency_tradeoff, "04-time-frequency-uncertainty"),
    "stft-ab": FigureSpec(stft_ab, "04-time-frequency-uncertainty"),
    "stft-waterfall": FigureSpec(stft_waterfall, "04-time-frequency-uncertainty"),
}
