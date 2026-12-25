"""STFT, framing and the time-frequency trade-off (chapter 06), and the debugger's STFT views."""

import numpy as np
import numpy.typing as npt
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from chordp.dsp.stft import RealArray, Stft, StftConfig, stft
from chordp.dsp.windows import get_window
from chordp.synth.chord import render_chord
from chordp.synth.signals import sine, sum_of_sines
from debugger.analysis import (
    MAX_WATERFALL_CELLS,
    SPECTROGRAM_RANGE_DB,
    AbMetrics,
    ab_metrics,
    downsample_heatmap,
    downsample_waveform,
    magnitude_db,
)
from debugger.composition.stft import ORACLE_STFT, OUR_STFT
from debugger.figures.common import FigureSpec, heatmap, stft_axes
from debugger.settings import SAMPLE_RATE, Settings, to_chord_config, to_stft_config

DOC = "06-time-frequency-uncertainty"


# --- STFT, framing and the time-frequency trade-off (chapter 06) ---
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


def clip_figure(y: RealArray, sr: int, stft_impl: Stft, config: StftConfig) -> go.Figure:
    """Waveform over spectrogram in one figure. The rows share the time axis, so zoom is linked.

    `stft_impl` is injected; this function does not know which implementation it got.
    """
    spec = stft_impl(y, sr, config)
    mag = np.abs(spec)
    db = magnitude_db(spec, ref=float(mag.max()) or 1.0)
    times, freqs = stft_axes(spec, sr, config)
    t, wave = downsample_waveform(np.arange(len(y)) / sr, y)

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.3, 0.7], vertical_spacing=0.04
    )
    fig.add_trace(go.Scattergl(x=t, y=wave, mode="lines", name="waveform"), row=1, col=1)
    fig.add_trace(
        heatmap(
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
    y: RealArray,
    sr: int,
    ours: Stft,
    oracle: Stft,
    config: StftConfig,
    names: tuple[str, str] = ("ours", "oracle"),
) -> tuple[go.Figure, AbMetrics]:
    """Our STFT, the oracle's and their difference in dB on one time axis, plus the metrics.

    Both implementations are injected; `names` label their panels. dB values are relative to the
    oracle's peak magnitude, so the difference panel reads as "error this many dB below the
    loudest bin".
    """
    a = ours(y, sr, config)
    b = oracle(y, sr, config)
    metrics = ab_metrics(a, b)
    ref = float(np.abs(b).max()) or 1.0
    times, freqs = stft_axes(b, sr, config)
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
        fig.update_yaxes(title_text="frequency (Hz)", range=[0, 6000], row=row, col=1)
    fig.update_xaxes(title_text="time (s)", row=3, col=1)
    fig.update_layout(template="plotly_white", height=900, showlegend=False, margin={"t": 40})
    return fig, metrics


def stft_ab(seed: int) -> go.Figure:
    """Chapter 06: our STFT, librosa's and their difference, default chord at the default config.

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
    times, freqs = stft_axes(spec, sr, config)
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
    """Chapter 06: the default chord's STFT at the default config as a 3D waterfall."""
    settings = Settings(seed=seed)
    y, _ = render_chord(to_chord_config(settings), sr=SAMPLE_RATE, seed=seed)
    fig = waterfall_figure(y, SAMPLE_RATE, OUR_STFT, to_stft_config(settings))
    fig.update_layout(width=1100)
    return fig


FIGURES: dict[str, FigureSpec] = {
    "stft-framing": FigureSpec(stft_framing, DOC),
    "time-frequency-tradeoff": FigureSpec(time_frequency_tradeoff, DOC),
    "stft-ab": FigureSpec(stft_ab, DOC),
    "stft-waterfall": FigureSpec(stft_waterfall, DOC),
}
