"""Onset detection (chapter 09) and the debugger's onset view."""

from collections.abc import Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from chordp.dsp.onsets import (
    OnsetDetection,
    OnsetPickingConfig,
    OnsetStrengthConfig,
    adaptive_threshold,
    detect_onsets,
    flux_times,
    normalize,
    usable_frames,
)
from chordp.dsp.stft import RealArray, StftConfig
from chordp.synth.chord import ChordConfig, render_chord
from chordp.synth.progression import ProgressionConfig, Strum, render_progression
from debugger.analysis import SPECTROGRAM_RANGE_DB, downsample_waveform, magnitude_db
from debugger.composition.onset_picking import OUR_ONSET_PICKING
from debugger.composition.onset_strength import OUR_ONSET_STRENGTH
from debugger.composition.stft import OUR_STFT
from debugger.figures.common import FigureSpec, heatmap, stft_axes

DOC = "09-onset-detection"
SR = 22_050
TRUTH_COLOR = "#2ca02c"
NOTE_COLOR = "#999999"
DETECTED_COLOR = "#d62728"


def _vline(fig: go.Figure, t: float, name: str, color: str, dash: str, first: bool) -> None:
    fig.add_shape(
        type="line",
        x0=t,
        x1=t,
        y0=0,
        y1=1,
        yref="paper",
        line={"color": color, "dash": dash, "width": 1.5},
        name=name,
        showlegend=first,
    )


def onset_figure(
    y: RealArray,
    sr: int,
    detection: OnsetDetection,
    stft_config: StftConfig,
    picking_config: OnsetPickingConfig,
    *,
    strum_onsets: Sequence[float],
    note_onsets: Sequence[float] = (),
) -> go.Figure:
    """The waveform over the onset strength, with the threshold, the onsets found and the truth.

    The curve is shown as the picker sees it, scaled to [0, 1] over the frames it gets. Both
    rows hang on one x axis (`xaxis`, seconds), stacked on y-axis domains, so the time-range
    sync moves them together.
    """
    usable = detection.usable
    times = detection.envelope_times
    shown = normalize(detection.envelope[:usable])
    threshold = adaptive_threshold(
        shown, picking_config.windows(sr / stft_config.hop), picking_config.delta
    )
    t, wave = downsample_waveform(np.arange(len(y)) / sr, y)

    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=t, y=wave, mode="lines", name="waveform", yaxis="y2"))
    fig.add_trace(
        go.Scatter(x=times[:usable], y=shown, mode="lines+markers", name="onset strength")
    )
    fig.add_trace(
        go.Scatter(
            x=times[:usable], y=threshold, mode="lines", name="threshold", line={"dash": "dot"}
        )
    )
    fig.add_trace(
        go.Scatter(
            x=detection.times,
            y=shown[detection.frames],
            mode="markers",
            name="detected onsets",
            marker={"color": DETECTED_COLOR, "size": 11, "symbol": "x"},
        )
    )
    for i, onset in enumerate(note_onsets):
        _vline(fig, onset, "note onset", NOTE_COLOR, "dot", i == 0)
    for i, onset in enumerate(strum_onsets):
        _vline(fig, onset, "true strum onset", TRUTH_COLOR, "dash", i == 0)
    for i, onset in enumerate(detection.times):
        _vline(fig, float(onset), "detected onset", DETECTED_COLOR, "solid", i == 0)
    if usable < len(times):
        fig.add_vrect(
            x0=float(times[usable]),
            x1=len(y) / sr,
            fillcolor="lightgray",
            opacity=0.4,
            line_width=0,
            name="frames past the end of the clip",
        )
    fig.update_layout(
        template="plotly_white",
        height=560,
        margin={"t": 40},
        xaxis={"title": "time (s)"},
        yaxis={"domain": [0.0, 0.55], "title": "strength (scaled)"},
        yaxis2={"domain": [0.65, 1.0], "title": "amplitude"},
        legend={"orientation": "h", "y": -0.15},
    )
    return fig


def readout(
    detection: OnsetDetection, sr: int, stft_config: StftConfig, note_onsets: Sequence[float]
) -> str:
    """What the panel found, against the truth, in one line."""
    n = len(detection.times)
    found = f"{n} onset{'' if n == 1 else 's'}"
    if n:
        found += " at " + ", ".join(f"{t:.3f}" for t in detection.times) + " s"
    notes = ", ".join(f"{t:.3f}" for t in note_onsets)
    frame_ms = 1000 * stft_config.n_fft / sr
    hop_ms = 1000 * stft_config.hop / sr
    return (
        f"{found}   |   first note at {min(note_onsets):.3f} s, notes at {notes} s   |   "
        f"frame {frame_ms:.0f} ms, hop {hop_ms:.1f} ms"
    )


def _detect(y: RealArray, stft_config: StftConfig = StftConfig()) -> OnsetDetection:  # noqa: B008
    return detect_onsets(
        y,
        SR,
        stft=OUR_STFT,
        strength=OUR_ONSET_STRENGTH,
        picking=OUR_ONSET_PICKING,
        stft_config=stft_config,
    )


# --- Chapter 09 ---
PROGRESSION = (
    ((1, 3), (2, 2), (3, 0), (4, 1), (5, 0)),  # C
    ((0, 3), (1, 2), (2, 0), (3, 0), (4, 0), (5, 3)),  # G
    ((1, 0), (2, 2), (3, 2), (4, 1), (5, 0)),  # Am
    ((2, 0), (3, 2), (4, 3), (5, 1)),  # Dm
)
STRUM_S = 0.75
SPECTROGRAM_MAX_HZ = 3000.0


def onset_detection(seed: int) -> go.Figure:
    """Four strums: the waveform, the spectrogram, the onset strength, the threshold and the
    onsets found. The spectrogram hangs on the same time axis, on a third y-axis domain.

    The seed picks each strum's speed (10 to 30 ms between strings) and the synth noise.
    """
    rng = np.random.default_rng(seed)
    strums = tuple(
        Strum(
            i * STRUM_S,
            ChordConfig(
                positions,
                strum_ms=float(rng.uniform(10.0, 30.0)),
                direction="down" if i % 2 == 0 else "up",
                duration=STRUM_S,
            ),
        )
        for i, positions in enumerate(PROGRESSION)
    )
    y, truth = render_progression(ProgressionConfig(strums), sr=SR, seed=seed)
    config = StftConfig()
    detection = _detect(y, config)
    fig = onset_figure(
        y,
        SR,
        detection,
        config,
        OnsetPickingConfig(),
        strum_onsets=[s.onset_s for s in truth],
        note_onsets=[n.onset_s for s in truth for n in s.notes],
    )
    spec = OUR_STFT(y, SR, config)
    db = magnitude_db(spec, ref=float(np.abs(spec).max()))
    times, freqs = stft_axes(spec, SR, config)
    band = freqs <= SPECTROGRAM_MAX_HZ
    spectrogram = heatmap(
        db[band],
        times,
        freqs[band],
        zmin=-SPECTROGRAM_RANGE_DB,
        zmax=0.0,
        colorbar={"title": "dB", "len": 0.3, "y": 0.55},
        name="spectrogram",
    )
    spectrogram.yaxis = "y3"
    spectrogram.showscale = False
    fig.add_trace(spectrogram)
    fig.update_layout(
        title="Spectral flux of four strums, n_fft = 2048, hop = 512",
        height=760,
        yaxis={"domain": [0.0, 0.36]},
        yaxis3={"domain": [0.42, 0.74], "title": "frequency (Hz)"},
        yaxis2={"domain": [0.8, 1.0]},
    )
    return fig


MERGING_N_FFTS = (512, 1024, 2048, 4096)
MERGING_STRUM_MS = 60.0
MERGING_HOP = 256  # the same in every row, so that only the frame length changes
E_MAJOR = ((0, 0), (1, 2), (2, 2), (3, 1), (4, 0), (5, 0))


def strum_merging(seed: int) -> go.Figure:
    """One slow strum of six strings, 60 ms apart, seen through four frame lengths.

    The hop is 256 in every row, and the gap is twice the picker's 30 ms windows, so only the
    frame length changes between rows. As it grows, the rise of each string spreads over more
    frames and the dip between two strings fills in: the peaks of the later strings shrink
    until the threshold drops some of them (n_fft 2048), and then join into one flat bump
    (4096). The seed picks the synth noise.
    """
    y, notes = render_chord(
        ChordConfig(E_MAJOR, strum_ms=MERGING_STRUM_MS, duration=1.0), sr=SR, seed=seed
    )
    titles = []
    detections = []
    for n_fft in MERGING_N_FFTS:
        detection = _detect(y, StftConfig(n_fft=n_fft, hop_length=MERGING_HOP))
        detections.append(detection)
        n = len(detection.times)
        titles.append(
            f"n_fft = {n_fft} ({1000 * n_fft / SR:.0f} ms frames, hop {MERGING_HOP}): "
            f"{n} onset{'' if n == 1 else 's'}"
        )
    fig = make_subplots(rows=len(MERGING_N_FFTS), cols=1, shared_xaxes=True, subplot_titles=titles)
    for row, detection in enumerate(detections, start=1):
        shown = normalize(detection.envelope[: detection.usable])
        times = detection.envelope_times[: detection.usable]
        picking = OnsetPickingConfig()
        threshold = adaptive_threshold(shown, picking.windows(SR / MERGING_HOP), picking.delta)
        fig.add_trace(
            go.Scatter(
                x=times, y=shown, mode="lines+markers", name="onset strength", showlegend=row == 1
            ),
            row=row,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=times,
                y=threshold,
                mode="lines",
                name="threshold",
                line={"dash": "dot", "color": "#00a087"},
                showlegend=row == 1,
            ),
            row=row,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=detection.times,
                y=shown[detection.frames],
                mode="markers",
                name="detected onsets",
                marker={"color": DETECTED_COLOR, "size": 11, "symbol": "x"},
                showlegend=row == 1,
            ),
            row=row,
            col=1,
        )
        for note in notes:
            fig.add_vline(
                x=note.onset_s,
                line={"color": NOTE_COLOR, "dash": "dot"},
                row=row,  # pyright: ignore[reportArgumentType]
                col=1,  # pyright: ignore[reportArgumentType]
            )
    fig.update_xaxes(range=[-0.05, 0.5])
    fig.update_xaxes(title_text="time (s); dotted: when each string starts", row=4, col=1)
    fig.update_layout(template="plotly_white", height=800, margin={"t": 60})
    return fig


RISE_N_FFTS = (512, 2048, 4096)
RISE_START_S = 0.5


def one_string_rise(y: RealArray, n_fft: int) -> tuple[RealArray, RealArray]:
    """The flux of `y` and its times at hop 256, for the string-rise figure and its test."""
    config = StftConfig(n_fft=n_fft, hop_length=MERGING_HOP)
    flux = OUR_ONSET_STRENGTH(np.abs(OUR_STFT(y, SR, config)), OnsetStrengthConfig())
    return flux, flux_times(len(flux), SR, config, lag=1)


def string_rise_clip(seed: int) -> RealArray:
    """An open low E that rings, and an open B string that starts at 0.5 s."""
    low, _ = render_chord(ChordConfig(((0, 0),), duration=1.0), sr=SR, seed=seed)
    high, _ = render_chord(ChordConfig(((4, 0),), duration=0.5), sr=SR, seed=seed + 1)
    start = round(RISE_START_S * SR)
    y = low.copy()
    y[start:] += high[: len(y) - start]
    return y


def string_rise(seed: int) -> go.Figure:
    """One string that enters while another rings, seen through three frame lengths.

    The flux is in dB and not scaled, hop 256 in each. A longer window takes in the new string
    over more frames, because its tapered edge passes over the start more slowly, so the rise
    is spread over more frames and each gets less of it. The seed picks the synth noise.
    """
    y = string_rise_clip(seed)
    fig = go.Figure()
    for n_fft in RISE_N_FFTS:
        flux, times = one_string_rise(y, n_fft)
        peak = flux[times > 0.3].max()
        name = f"n_fft = {n_fft} ({1000 * n_fft / SR:.0f} ms), peak {peak:.1f} dB"
        fig.add_trace(go.Scatter(x=times, y=flux, mode="lines+markers", name=name))
    fig.add_vline(x=RISE_START_S, line={"color": TRUTH_COLOR, "dash": "dash"})
    fig.update_xaxes(
        range=[RISE_START_S - 0.12, RISE_START_S + 0.12],
        title_text="time (s); dashed: the B string starts",
    )
    fig.update_yaxes(title_text="flux (dB)")
    fig.update_layout(
        template="plotly_white", height=420, margin={"t": 40}, legend={"x": 0.6, "y": 0.95}
    )
    return fig


FRAME_TIME_N_FFT = 2048
FRAME_TIME_HOP = 512


def flux_frame_time(seed: int) -> go.Figure:
    """The same flux values at three times per frame: its center, ours and librosa's.

    A tone starts from silence. The frame center is n_fft / 2 - hop before our time (the first
    sample a frame adds), and librosa's time (the last one) is a hop after ours. The cross is
    the frame the picker takes, which is not always the peak: it only has to beat the frame
    before it and pass the threshold. The seed picks the start and the pitch of the tone.
    """
    rng = np.random.default_rng(seed)
    onset_s = float(rng.uniform(0.3, 0.4))
    freq = float(rng.uniform(150.0, 600.0))
    n = np.arange(SR)
    start = round(onset_s * SR)
    y = np.where(n >= start, np.sin(2 * np.pi * freq * (n - start) / SR), 0.0)
    y *= np.exp(-3.0 * np.maximum(n - start, 0) / SR)
    config = StftConfig(n_fft=FRAME_TIME_N_FFT, hop_length=FRAME_TIME_HOP)
    magnitude = np.abs(OUR_STFT(y, SR, config))
    flux = OUR_ONSET_STRENGTH(magnitude, OnsetStrengthConfig())
    centers = np.arange(len(flux)) * config.hop / SR
    ours = flux_times(len(flux), SR, config, lag=1)
    conventions = (
        ("frame center: m hop / sr", centers),
        ("ours: first sample frame m adds", ours),
        ("librosa: last sample frame m adds", ours + config.hop / SR),
    )
    # The tone is cut at the end of the clip, and that click is no onset (see `usable_frames`).
    usable = usable_frames(len(y), config)
    picked = int(OUR_ONSET_PICKING(flux[:usable], SR / config.hop, OnsetPickingConfig())[0])
    titles = [
        f"{name}; picked {1000 * (times[picked] - start / SR):+.0f} ms from the start"
        for name, times in conventions
    ]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, subplot_titles=titles)
    for row, (name, times) in enumerate(conventions, start=1):
        fig.add_trace(
            go.Scatter(
                x=times,
                y=flux,
                mode="markers+lines",
                name=name,
                showlegend=False,
            ),
            row=row,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=[times[picked]],
                y=[flux[picked]],
                mode="markers",
                name="picked",
                marker={"color": DETECTED_COLOR, "size": 12, "symbol": "x"},
                showlegend=False,
            ),
            row=row,
            col=1,
        )
        fig.add_vline(
            x=start / SR,
            line={"color": TRUTH_COLOR, "dash": "dash"},
            row=row,  # pyright: ignore[reportArgumentType]
            col=1,  # pyright: ignore[reportArgumentType]
        )
    fig.update_xaxes(range=[onset_s - 0.15, onset_s + 0.15])
    fig.update_xaxes(title_text="time (s); dashed: the tone starts", row=3, col=1)
    fig.update_yaxes(title_text="flux (dB)")
    fig.update_layout(template="plotly_white", height=650, margin={"t": 60})
    return fig


FIGURES = {
    "onset-detection": FigureSpec(onset_detection, DOC),
    "strum-merging": FigureSpec(strum_merging, DOC),
    "flux-frame-time": FigureSpec(flux_frame_time, DOC),
    "string-rise": FigureSpec(string_rise, DOC),
}
