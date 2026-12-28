"""Peaks and harmonic summation (chapter 11), and the debugger's view of its iterations."""

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from bench.estimators import NOTE_N_FFT
from chordp.dsp.stft import RealArray, Stft, StftConfig
from chordp.pitch.notes import NoteConfig, NoteEstimate, frame_rms
from chordp.pitch.peaks import PeakConfig, find_peaks, nearest_note
from chordp.synth.chord import ChordConfig, NoteTruth, render_chord
from chordp.synth.signals import sine
from chordp.synth.strings import cents_between, midi_to_hz
from debugger.composition.notes import OUR_NOTES
from debugger.composition.stft import OUR_STFT
from debugger.figures.common import FigureSpec
from debugger.settings import SAMPLE_RATE

DOC = "11-harmonic-series-and-octave-ambiguity"

NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
KEPT, CANCELLED, OTHER, TRUTH = "#2a78d6", "#eb6834", "#a3a29c", "#52514e"
SPECTRUM_HZ = (70.0, 6000.0)
TICKS = (40, 45, 52, 57, 64, 69, 76, 81, 88, 93, 100, 105)  # the E's and A's


def note_name(midi: int) -> str:
    """Scientific pitch notation: 69 is A4."""
    return f"{NAMES[midi % 12]}{midi // 12 - 1}"


def note_label(frequency: float) -> str:
    """The nearest note and the deviation from it: "A2 +3"."""
    midi, cents = nearest_note(frequency)
    return f"{note_name(midi)} {cents:+.0f}"


def segment_spectrum(
    y: RealArray, sr: int, stft_impl: Stft, config: StftConfig
) -> tuple[RealArray, RealArray]:
    """One magnitude spectrum for the whole clip, and the Hz of its bins."""
    magnitudes = frame_rms(np.abs(stft_impl(y, sr, config)))
    return magnitudes, np.arange(len(magnitudes)) * sr / config.n_fft


def _stems(x: RealArray, low: RealArray, high: RealArray) -> tuple[list[Any], list[Any]]:
    """One vertical line per point, as a single trace: None lifts the pen."""
    xs: list[Any] = []
    ys: list[Any] = []
    for f, a, b in zip(x, low, high, strict=True):
        xs += [float(f), float(f), None]
        ys += [float(a), float(b), None]
    return xs, ys


def add_peaks(
    fig: go.Figure, estimate: NoteEstimate, step: int, *, row: int, col: int, legend: bool = True
) -> None:
    """The peaks before iteration `step`; for those of the chosen note, what is cancelled."""
    iteration = estimate.iterations[step]
    cancelled = np.zeros(len(iteration.residual))
    for partial in iteration.partials:
        cancelled[partial.peak] += partial.cancelled
    claimed = cancelled > 0.0
    left = iteration.residual - cancelled
    f = estimate.peaks.frequencies
    for name, color, keep, low, high in (
        ("other peaks", OTHER, ~claimed, np.zeros(len(f)), left),
        ("partials of the chosen note: what stays", KEPT, claimed, np.zeros(len(f)), left),
        ("what is cancelled", CANCELLED, claimed, left, iteration.residual),
    ):
        x, y = _stems(f[keep], low[keep], high[keep])
        names = [t for p in f[keep] for t in (note_label(float(p)),) * 3]
        stems = go.Scatter(
            x=x,
            y=y,
            text=names,
            hovertemplate="%{x:.1f} Hz, %{text} cents",
            mode="lines",
            name=name,
            line={"color": color, "width": 3},
        )
        fig.add_trace(
            stems.update(showlegend=legend),
            row=row,
            col=col,
        )


def add_salience(
    fig: go.Figure,
    estimate: NoteEstimate,
    step: int,
    truth: Sequence[NoteTruth],
    *,
    row: int,
    col: int,
    legend: bool = True,
) -> None:
    """The salience of every candidate at iteration `step`, over dotted lines at the true notes."""
    iteration = estimate.iterations[step]
    top = max(i.peak_salience for i in estimate.iterations) * 1.15
    f0 = np.array(sorted({n.f0_hz for n in truth}))
    x, y = _stems(f0, np.zeros(len(f0)), np.full(len(f0), top))
    line = {"color": TRUTH, "dash": "dot", "width": 1}
    traces = (
        go.Scatter(x=x, y=y, mode="lines", name="true notes", line=line),
        go.Scatter(
            x=estimate.candidates_hz,
            y=iteration.salience,
            mode="lines",
            name="salience",
            line={"color": KEPT, "width": 2},
        ),
        go.Scatter(
            x=[iteration.f0_hz],
            y=[iteration.peak_salience],
            mode="markers+text",
            text=[note_label(iteration.f0_hz).split()[0]],
            textposition="top center",
            name="chosen note" if iteration.accepted else "best candidate, rejected: stop",
            marker={
                "color": CANCELLED,
                "size": 11,
                "symbol": "circle" if iteration.accepted else "x",
            },
        ),
    )
    for trace in traces:
        fig.add_trace(trace.update(showlegend=legend), row=row, col=col)


def _note_axis(low: float, high: float) -> dict[str, Any]:
    """A logarithmic frequency axis with note names."""
    return {
        "type": "log",
        "range": [float(np.log10(low)), float(np.log10(high))],
        "tickvals": [midi_to_hz(m) for m in TICKS],
        "ticktext": [note_name(m) for m in TICKS],
    }


def iteration_figure(estimate: NoteEstimate, truth: Sequence[NoteTruth], step: int) -> go.Figure:
    """Iteration `step` (from 0): the peaks over the salience, on one frequency axis."""
    if not estimate.iterations:
        raise ValueError("the spectrum has no peaks, so there is no iteration to show")
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        subplot_titles=(
            "Peaks left before this iteration",
            "Salience of each candidate f0",
        ),
    )
    add_peaks(fig, estimate, step, row=1, col=1)
    add_salience(fig, estimate, step, truth, row=2, col=1)
    fig.update_xaxes(**_note_axis(*SPECTRUM_HZ))
    fig.update_xaxes(title_text="frequency (note names, log scale)", row=2, col=1)
    # Fixed ranges, so that stepping shows the peaks and the salience shrink.
    top = max(i.peak_salience for i in estimate.iterations) * 1.15
    fig.update_yaxes(title_text="compressed magnitude", range=[0, 1.05], row=1, col=1)
    fig.update_yaxes(title_text="salience", range=[0, top], row=2, col=1)
    fig.update_layout(
        template="plotly_white",
        height=650,
        margin={"t": 40},
        legend={"orientation": "h", "y": -0.14},
        uirevision="notes",  # keep the zoom while stepping
    )
    return fig


# --- Figures of chapter 11 ---
E_MAJOR = ((0, 0), (1, 2), (2, 2), (3, 1), (4, 0), (5, 0))
A2 = ((1, 0),)


def _estimate(
    positions: tuple[tuple[int, int], ...], synth: Literal["additive", "karplus-strong"], seed: int
) -> tuple[NoteEstimate, tuple[NoteTruth, ...]]:
    config = ChordConfig(positions, synth=synth, duration=1.0)
    y, truth = render_chord(config, sr=SAMPLE_RATE, seed=seed)
    stft_config = StftConfig(n_fft=NOTE_N_FFT, center=False)
    spectrum = segment_spectrum(y, SAMPLE_RATE, OUR_STFT, stft_config)
    return OUR_NOTES(*spectrum, NoteConfig()), truth


LADDERS = (  # name, ratio to A2 as two whole numbers
    ("A2", 1, 1),
    ("E3, 3:2", 3, 2),
    ("D3, 4:3", 4, 3),
    ("C#3, 5:4", 5, 4),
    ("A3, 2:1", 2, 1),
    ("E4, 3:1", 3, 1),
)


def partial_ladders(seed: int) -> go.Figure:
    """The partials of A2 (110 Hz) over those of five other notes. Nothing here is random."""
    fig = go.Figure()
    f = np.arange(1, 13, dtype=np.float64) * 110.0
    x, y = _stems(f, np.full(12, -0.5), np.full(12, len(LADDERS) - 0.5))
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name="partials of A2", showlegend=False))
    fig.update_traces(line={"color": "#dcdbd6", "width": 1})
    rows = range(len(LADDERS) - 1, -1, -1)
    for name, shared, color, symbol in (
        ("on a partial of A2", True, CANCELLED, "circle"),
        ("on its own", False, KEPT, "circle-open"),
    ):
        points = [
            (110.0 * m * p / q, row)
            for row, (_, p, q) in zip(rows, LADDERS, strict=True)
            for m in range(1, 13)
            if 110 * m * p / q <= 1330 and (m * p % q == 0) == shared
        ]
        marker = {"color": color, "symbol": symbol, "size": 11, "line": {"width": 2}}
        px, py = zip(*points, strict=True)
        fig.add_trace(go.Scatter(x=px, y=py, mode="markers", name=name, marker=marker))
    fig.update_xaxes(title_text="frequency (Hz)", range=[60, 1370], dtick=110, tick0=110)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(tickvals=list(rows), ticktext=[name for name, _, _ in LADDERS])
    fig.update_yaxes(showgrid=False, zeroline=False)
    fig.update_layout(template="plotly_white", width=1000, height=400, margin={"t": 20})
    fig.update_layout(legend={"orientation": "h", "y": -0.2})
    return fig


def two_notes_by_hand(seed: int) -> go.Figure:
    """The example by hand: the two strings, and what stays after each round. Nothing is random."""
    n = np.arange(1, 5)
    f = np.array([110, 165, 220, 330, 440, 495, 660])
    a2 = np.where(np.isin(f, 110 * n), 24.0 * 110 / f, 0.0)
    e3 = np.where(np.isin(f, 165 * n), 18.0 * 165 / f, 0.0)

    def cancel(peaks: RealArray, f0: int) -> RealArray:
        return np.where(np.isin(f, f0 * n), peaks * (1 - f0 / f), peaks)

    first = cancel(a2 + e3, 110)
    second = cancel(first, 165)
    panels = (
        ("the spectrum", (("from A2", a2, KEPT), ("from E3", e3, CANCELLED))),
        ("after A2 is cancelled", (("left", first, OTHER),)),
        ("after E3 is cancelled too", (("left", second, OTHER),)),
    )
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True, subplot_titles=[t for t, _ in panels])
    labels = [str(v) for v in f]
    for col, (_, parts) in enumerate(panels, start=1):
        for name, height, color in parts:
            bar = go.Bar(x=labels, y=height, name=name, marker={"color": color}, showlegend=col < 3)
            fig.add_trace(bar, row=1, col=col)
        total = np.sum([height for _, height, _ in parts], axis=0)
        text = [f"{v:.3g}" for v in total]
        top = go.Scatter(x=labels, y=total, text=text, mode="text", textposition="top center")
        fig.add_trace(top.update(showlegend=False, name="height"), row=1, col=col)
    fig.update_xaxes(type="category", title_text="frequency of the peak (Hz)")
    fig.update_yaxes(title_text="height", range=[0, 27], row=1, col=1)
    fig.update_layout(template="plotly_white", barmode="stack", width=1100, height=380)
    fig.update_layout(margin={"t": 40}, legend={"orientation": "h", "y": -0.25})
    return fig


def peak_interpolation(seed: int) -> go.Figure:
    """The error of a peak's frequency in cents, from the bin alone and with the parabola.

    One tone per point, from the low E up. The seed picks the phases.
    """
    rng = np.random.default_rng(seed)
    tones = np.geomspace(80.0, 1320.0, 1000)
    raw, refined = np.zeros(len(tones)), np.zeros(len(tones))
    config = StftConfig(n_fft=NOTE_N_FFT, center=False)
    for i, f in enumerate(tones):
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        y = sine(f, sr=SAMPLE_RATE, duration=NOTE_N_FFT / SAMPLE_RATE, phase=phase)
        magnitudes, freqs = segment_spectrum(y, SAMPLE_RATE, OUR_STFT, config)
        raw[i] = cents_between(float(freqs[np.argmax(magnitudes)]), f)
        peak = find_peaks(magnitudes, freqs, PeakConfig(range_db=3.0)).frequencies[0]
        refined[i] = cents_between(float(peak), f)
    worst = f"parabola: at most {np.abs(refined).max():.1f} cents"
    fig = go.Figure(
        [
            go.Scatter(x=tones, y=y, name=name, mode="markers", marker={"color": color, "size": 4})
            for y, name, color in ((raw, "largest bin", OTHER), (refined, worst, KEPT))
        ]
    )
    fig.update_xaxes(**_note_axis(80.0, 1320.0), title_text="frequency of the tone")
    fig.update_yaxes(title_text="error (cents)")
    fig.update_layout(template="plotly_white", width=1000, height=420, margin={"t": 30})
    fig.update_layout(legend={"x": 0.65, "y": 1, "itemsizing": "constant"})
    return fig


def harmonic_summation_steps(seed: int) -> go.Figure:
    """The first three iterations on an open E major. The seed picks the phases of the strings."""
    estimate, truth = _estimate(E_MAJOR, "additive", seed)
    steps = range(min(3, len(estimate.iterations)))
    titles = [f"{s + 1}. finds {note_label(estimate.iterations[s].f0_hz)} cents" for s in steps]
    return _columns([(estimate, truth, s) for s in steps], titles)


def octave_error(seed: int) -> go.Figure:
    """One A2 on both synths, at the second iteration. The seed picks the noise of the pluck.

    A3 has its partials on the even partials of A2. In the additive string they fall as 1/n and
    what stays of them is too little for a second note. Karplus-Strong is plucked with white noise,
    so its partials do not fall at first, as those of a real pluck do, and their strengths are
    random too. The octave then still finds enough in what is left.
    """
    cases: list[tuple[NoteEstimate, tuple[NoteTruth, ...], int]] = []
    titles: list[str] = []
    for synth in ("additive", "karplus-strong"):
        estimate, truth = _estimate(A2, synth, seed)
        found = ", ".join(note_label(f).split()[0] for f in estimate.frequencies)
        cases.append((estimate, truth, min(1, len(estimate.iterations) - 1)))
        titles.append(f"{synth}: played A2, reported {found}")
    return _columns(cases, titles)


def _columns(
    cases: Sequence[tuple[NoteEstimate, tuple[NoteTruth, ...], int]], titles: Sequence[str]
) -> go.Figure:
    """One column per case, the peaks over the salience, on shared scales."""
    fig = make_subplots(
        rows=2,
        cols=len(cases),
        subplot_titles=titles,
        shared_xaxes=True,
        shared_yaxes=True,
        vertical_spacing=0.08,
        horizontal_spacing=0.03,
    )
    for col, (estimate, truth, step) in enumerate(cases, start=1):
        add_peaks(fig, estimate, step, row=1, col=col, legend=col == 1)
        add_salience(fig, estimate, step, truth, row=2, col=col, legend=False)
        fig.update_xaxes(title_text="frequency (log scale)", row=2, col=col)
    fig.update_xaxes(**_note_axis(70.0, 3000.0))
    top = max(i.peak_salience for estimate, _, _ in cases for i in estimate.iterations) * 1.2
    fig.update_yaxes(range=[0, 1.05], row=1)
    fig.update_yaxes(range=[0, top], row=2)
    fig.update_yaxes(title_text="magnitude left", row=1, col=1)
    fig.update_yaxes(title_text="salience (dotted: true notes)", row=2, col=1)
    fig.update_layout(
        template="plotly_white",
        width=1300,
        height=600,
        margin={"t": 50},
        legend={"orientation": "h", "y": -0.14},
    )
    return fig


FIGURES: dict[str, FigureSpec] = {
    "partial-ladders": FigureSpec(partial_ladders, DOC),
    "two-notes-by-hand": FigureSpec(two_notes_by_hand, DOC),
    "peak-interpolation": FigureSpec(peak_interpolation, DOC),
    "harmonic-summation-steps": FigureSpec(harmonic_summation_steps, DOC),
    "octave-error": FigureSpec(octave_error, DOC),
}
