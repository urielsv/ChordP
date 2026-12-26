"""DFT, FFT and phasors (chapter 04): products of waves, sums of phasors and the phasor helix."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from chordp.dsp.stft import RealArray
from chordp.synth.signals import sine
from debugger.analysis import helix
from debugger.figures.common import FigureSpec

DOC = "04-dft-fft-and-phasors"
BLUE, ORANGE, AQUA, PINK, GRAY = "#257de0", "#f47230", "#00b894", "#ee7fac", "#8a8a8a"


# --- The product of two waves ---
WAVE_TONE = 3  # Hz, amplitude 1, for one second


def wave_product(seed: int) -> go.Figure:
    """A 3 Hz cosine and three probes, with the product of each pair under it.

    The average of the product is 1/2 for the same wave, and 0 for another frequency or for the
    same frequency a quarter turn late. Deterministic; the seed is unused.
    """
    del seed
    t = np.arange(960) / 960
    tone = np.cos(2 * np.pi * WAVE_TONE * t)
    probes = {
        "probe: 3 Hz": np.cos(2 * np.pi * 3 * t),
        "probe: 5 Hz": np.cos(2 * np.pi * 5 * t),
        "probe: 3 Hz, a quarter turn late": np.sin(2 * np.pi * 3 * t),
    }
    averages = [abs(round(float(np.mean(tone * p)), 2)) for p in probes.values()]
    fig = make_subplots(
        rows=2,
        cols=3,
        shared_xaxes=True,
        shared_yaxes=True,
        subplot_titles=(*probes, *(f"product: average {a:g}" for a in averages)),
        horizontal_spacing=0.03,
        vertical_spacing=0.12,
    )
    for col, probe in enumerate(probes.values(), start=1):
        product = tone * probe
        curves = (
            (1, tone, "signal, 3 Hz", {"color": BLUE, "width": 5}, None),
            (1, probe, "probe", {"color": ORANGE, "width": 2, "dash": "dash"}, None),
            (2, np.maximum(product, 0), "area above zero", {"width": 0, "color": AQUA}, "tozeroy"),
            (
                2,
                np.minimum(product, 0),
                "area below zero",
                {"width": 0, "color": PINK},
                "tozeroy",
            ),
            (2, product, "product", {"color": "#404040", "width": 1.5}, None),
        )
        for row, y, name, line, fill in curves:
            fig.add_trace(
                go.Scatter(
                    x=t,
                    y=y,
                    name=name,
                    line={**line, "simplify": False},
                    fill=fill,
                    mode="lines",
                    showlegend=col == 1,
                ),
                row=row,
                col=col,
            )
        fig.update_xaxes(title_text="time (s)", row=2, col=col)
    fig.update_yaxes(range=[-1.15, 1.15], tickvals=[-1, 0, 1])
    fig.update_layout(
        template="plotly_white",
        width=1200,
        height=560,
        margin={"l": 40, "r": 20, "t": 50, "b": 40},
        legend={"orientation": "h", "y": -0.14, "x": 0.5, "xanchor": "center"},
    )
    return fig


def _plane(fig: go.Figure, limit: float, cols: int) -> None:
    """The same square scale on the complex plane of every column."""
    ticks = {"range": [-limit, limit], "dtick": 1 if limit > 2 else 0.5}
    fig.update_xaxes(title_text="real", **ticks)
    for col in range(1, cols + 1):
        fig.update_yaxes(scaleanchor=f"x{col}" if col > 1 else "x", **ticks, row=1, col=col)
    fig.update_yaxes(title_text="imaginary", row=1, col=1)


# --- A cosine as two phasors ---
TWO_PHASORS_TURNS = 0.15  # how far the two phasors have turned


def two_phasors(seed: int) -> go.Figure:
    """Two half-length phasors that turn in opposite directions, and their sum on the real axis.

    Deterministic; the seed is unused.
    """
    del seed
    circle = np.exp(2j * np.pi * np.linspace(0, 1, 181))
    forwards = np.exp(2j * np.pi * TWO_PHASORS_TURNS) / 2
    backwards = np.conj(forwards)
    total = forwards + backwards
    fig = make_subplots(rows=1, cols=1)
    marks = {"symbol": "arrow", "angleref": "previous", "size": 16}
    paths = (
        ("circle of radius 1/2", circle / 2, "lines", {"color": "lightgray"}, None),
        (
            "copies that close the parallelogram",
            np.array([forwards, total, backwards]),
            "lines",
            {"color": GRAY, "width": 1, "dash": "dot"},
            None,
        ),
        (
            "turning forwards",
            np.array([0, forwards]),
            "lines+markers",
            {"color": BLUE, "width": 3},
            marks,
        ),
        (
            "turning backwards",
            np.array([0, backwards]),
            "lines+markers",
            {"color": ORANGE, "width": 3},
            marks,
        ),
        ("sum", np.array([0, total]), "lines+markers", {"color": "crimson", "width": 4}, marks),
    )
    for name, z, mode, line, marker in paths:
        fig.add_trace(
            go.Scatter(x=np.real(z), y=np.imag(z), mode=mode, name=name, line=line, marker=marker)
        )
    _plane(fig, 1.1, cols=1)
    labels = (
        (forwards, "turning forwards"),
        (backwards, "turning backwards"),
        (total, "their sum"),
    )
    for z, text in labels:
        fig.add_annotation(
            x=z.real,
            y=z.imag,
            text=text,
            showarrow=False,
            xanchor="left",
            yanchor="middle",
            xshift=10,
            font={"size": 15},
        )
    fig.update_layout(
        showlegend=False,
        template="plotly_white",
        width=560,
        height=520,
        margin={"l": 40, "r": 20, "t": 20, "b": 40},
    )
    return fig


# --- The DFT of the example by hand ---
BY_HAND = (3.0, 3.0, -1.0, -1.0)


def dft_by_hand(seed: int) -> go.Figure:
    """The four samples of the example, wound by each of the four probes, with their average.

    Deterministic; the seed is unused.
    """
    del seed
    size = len(BY_HAND)
    n = np.arange(size)
    fig = make_subplots(
        rows=1,
        cols=size,
        subplot_titles=[f"k = {k}" for k in range(size)],
        horizontal_spacing=0.04,
    )
    for k in range(size):
        col = k + 1
        points = np.array(BY_HAND) * np.exp(-2j * np.pi * k * n / size)
        center = points.mean()
        at: dict[tuple[float, float], list[str]] = {}
        for i, z in enumerate(points):
            spot = (round(float(z.real), 9), round(float(z.imag), 9))
            at.setdefault(spot, []).append(str(i))
        for (re, im), labels in at.items():
            fig.add_trace(
                go.Scatter(
                    x=[re],
                    y=[im],
                    mode="markers+text",
                    text=["n = " + ", ".join(labels)],
                    textposition="middle left" if im else "top center",
                    marker={"size": 10, "color": BLUE},
                    name="sample times phasor",
                    showlegend=False,
                ),
                row=1,
                col=col,
            )
        fig.add_trace(
            go.Scatter(
                x=[center.real],
                y=[center.imag],
                mode="markers",
                marker={"size": 14, "symbol": "x", "color": "crimson"},
                name="center of mass",
                showlegend=col == 1,
            ),
            row=1,
            col=col,
        )
    _plane(fig, 3.9, cols=size)
    fig.update_layout(
        template="plotly_white",
        width=1300,
        height=420,
        margin={"l": 40, "r": 20, "t": 40, "b": 40},
        legend={"orientation": "h", "y": -0.2, "x": 0.5, "xanchor": "center"},
    )
    return fig


# --- The phasor sum ---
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


# --- Phasor helix (chapter 04, debugger) ---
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
        title=f"probe {f:g} Hz: center of mass at {magnitude:.4f} from the axis{excerpt}",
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
            f"{f:g} Hz ({HELIX_DOC_NOTE}): the frequency of the tone,"
            "<br>so the center of mass leaves the axis"
        )
    else:
        verdict = (
            f"{f:g} Hz: not in the clip, which has only {HELIX_DOC_TONE:g} Hz,"
            "<br>so the center of mass stays on the axis"
        )
    return f"{verdict}<br>distance from the axis: {magnitude:.3f}"


def phasor_helix(seed: int) -> go.Figure:
    """Chapter 04: a 110 Hz tone (A2) seen through a 160 Hz probe, then through a 110 Hz probe.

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
    "wave-product": FigureSpec(wave_product, DOC),
    "two-phasors": FigureSpec(two_phasors, DOC),
    "dft-by-hand": FigureSpec(dft_by_hand, DOC),
    "phasor-sum": FigureSpec(phasor_sum, DOC),
    "phasor-helix": FigureSpec(phasor_helix, DOC),
}
