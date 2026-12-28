"""Complex numbers and phasors (chapter 02): turning points, their sums and their averages.

Every figure here is deterministic, so the builders ignore the seed.
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from chordp.dsp.stft import ComplexArray
from debugger.figures.common import AQUA, BLUE, GRAY, ORANGE, FigureSpec, complex_plane

DOC = "02-complex-numbers-and-phasors"
RED = "crimson"
CIRCLE = np.exp(2j * np.pi * np.linspace(0, 1, 181))
ARROW: dict[str, object] = {"symbol": "arrow", "angleref": "previous", "size": 15}
LAYOUT = {"template": "plotly_white", "margin": {"l": 50, "r": 20, "t": 40, "b": 45}}


def _path(
    z: ComplexArray,
    name: str,
    color: str,
    *,
    width: float = 2.5,
    mode: str = "lines",
    marker: dict[str, object] | None = None,
) -> go.Scatter:
    """Points of the complex plane joined by a line."""
    line = {"color": color, "width": width, "simplify": False}
    return go.Scatter(
        x=np.real(z),
        y=np.imag(z),
        name=name,
        mode=mode,
        line=line,
        marker=marker,
        showlegend=False,
    )


def _arrow(start: complex, stop: complex, name: str, color: str, width: float = 3) -> go.Scatter:
    z = np.array([start, stop])
    return _path(z, name, color, width=width, mode="lines+markers", marker=ARROW)


def _label(fig: go.Figure, z: complex, text: str, col: int = 1, **kwargs: object) -> None:
    style = {"xanchor": "left", "xshift": 10, "font": {"size": 15}, "showarrow": False}
    fig.add_annotation(
        **{"x": z.real, "y": z.imag, "text": text, "row": 1, "col": col, **style, **kwargs}
    )


# --- Sine and cosine as the coordinates of a turning point ---
NOW = 0.15  # turns


def rotation_to_waves(seed: int) -> go.Figure:
    """A point on the unit circle, and its two coordinates against the angle turned."""
    del seed
    fig = make_subplots(rows=1, cols=2, column_widths=[0.36, 0.64], horizontal_spacing=0.08)
    point = np.exp(2j * np.pi * NOW)
    for trace in (
        _path(CIRCLE, "circle", "lightgray"),
        _path(
            np.array([0, point]), "the point", GRAY, mode="lines+markers", marker={"size": [0, 13]}
        ),
        _path(np.array([0, point.real]), "horizontal", BLUE, width=6),
        _path(np.array([point.real, point]), "vertical", ORANGE, width=6),
    ):
        fig.add_trace(trace, row=1, col=1)
    turns = np.linspace(0, 1.5, 541)
    for name, f, color in (("cosine", np.cos, BLUE), ("sine", np.sin, ORANGE)):
        y = f(2 * np.pi * turns)
        curve = go.Scatter(
            x=turns, y=y, name=name, line={"color": color, "width": 2.5, "simplify": False}
        )
        now = f(2 * np.pi * NOW)
        # Side by side: on the same x, the taller bar would hide the other one.
        x_now = NOW - 0.008 if name == "cosine" else NOW + 0.008
        height = go.Scatter(
            x=[x_now, x_now],
            y=[0, now],
            name=f"{name} now",
            mode="lines+markers",
            line={"color": color, "width": 6},
            marker={"size": [0, 11]},
            showlegend=False,
        )
        fig.add_trace(curve, row=1, col=2)
        fig.add_trace(height, row=1, col=2)
    fig.update_xaxes(range=[-1.2, 1.2], tickvals=[-1, 0, 1], row=1, col=1)
    fig.update_yaxes(range=[-1.2, 1.2], tickvals=[-1, 0, 1])
    fig.update_yaxes(scaleanchor="x", row=1, col=1)
    fig.update_xaxes(title_text="turns", dtick=0.25, row=1, col=2)
    return fig.update_layout(LAYOUT, width=1050, height=400, legend={"x": 0.85, "y": 1.1})


# --- Multiplication ---
Z, W = 2 + 1j, 1 + 2j


def multiply_is_turn(seed: int) -> go.Figure:
    """w times z, built as one copy of z and two copies of z turned by a quarter."""
    del seed
    fig = make_subplots(rows=1, cols=2, subplot_titles=("the two factors", "the product"))
    fig.add_trace(_arrow(0, Z, "z", BLUE), row=1, col=1)
    fig.add_trace(_arrow(0, W, "w", ORANGE), row=1, col=1)
    fig.add_trace(_arrow(0, Z, "one z", BLUE), row=1, col=2)
    fig.add_trace(_arrow(Z, Z + 2 * 1j * Z, "two quarter-turned z", AQUA), row=1, col=2)
    fig.add_trace(_arrow(0, W * Z, "w times z", RED, 4), row=1, col=2)
    _label(fig, Z, "z = 2 + i")
    _label(fig, W, "w = 1 + 2i")
    _label(fig, Z, "1 · z", col=2)
    _label(fig, Z + 1j * Z, "2 · iz", col=2)
    _label(fig, W * Z, "wz = 5i", col=2)
    for col in (1, 2):
        fig.update_xaxes(range=[-2.6, 4.4], dtick=1, title_text="real", row=1, col=col)
        fig.update_yaxes(
            range=[-0.6, 5.6], dtick=1, scaleanchor=f"x{col}" if col > 1 else "x", row=1, col=col
        )
    fig.update_yaxes(title_text="imaginary", row=1, col=1)
    return fig.update_layout(LAYOUT, width=1000, height=500)


# --- The Taylor series of the exponential, as a walk ---
WALK_ANGLE, WALK_TERMS = 2.0, 12


def taylor_path(seed: int) -> go.Figure:
    """The terms of e^{iθ} for θ = 2, laid end to end from the origin."""
    del seed
    fig = make_subplots(rows=1, cols=1)
    n = np.arange(1, WALK_TERMS)
    terms = np.cumprod(np.concatenate([[1], 1j * WALK_ANGLE / n]))
    corners = np.concatenate([[0], np.cumsum(terms)])
    fig.add_trace(_path(CIRCLE, "circle of radius 1", "lightgray"), row=1, col=1)
    arc = np.exp(1j * np.linspace(0, WALK_ANGLE, 91))
    fig.add_trace(_path(arc, "arc of length 2", ORANGE, width=6), row=1, col=1)
    # The last steps are too short for an arrowhead.
    heads: dict[str, object] = ARROW | {
        "opacity": 1,
        "size": [15 if n < 7 else 0 for n in range(corners.size)],
    }
    walk = _path(corners, "terms of the series", BLUE, mode="lines+markers", marker=heads)
    fig.add_trace(walk, row=1, col=1)
    names = ("1", "iθ", "-θ²/2", "-iθ³/6", "θ⁴/24")
    for name, a, b in zip(names, corners, corners[1:], strict=False):
        across = abs((b - a).real) > abs((b - a).imag)
        shift = {"yshift": 14, "xshift": 0, "xanchor": "center"} if across else {}
        _label(fig, complex(a + b) / 2, name, **shift)
    _label(fig, complex(corners[-1]), "e<sup>iθ</sup>", xanchor="right", xshift=-12, yshift=4)
    complex_plane(fig, 2.3, cols=1)
    fig.update_xaxes(range=[-1.5, 1.7], dtick=0.5)
    fig.update_yaxes(range=[-0.7, 2.3], dtick=0.5)
    return fig.update_layout(LAYOUT, width=640, height=600)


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
    complex_plane(fig, 1.1, cols=1)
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


# --- Adding two waves of the same frequency ---
FIRST, SECOND = 3 + 0j, -4j  # 3 cos θ, and 4 cos(θ - 90°)


def adding_phasors(seed: int) -> go.Figure:
    """3 cos θ + 4 cos(θ - 90°), as arrows on the left and as waves on the right."""
    del seed
    fig = make_subplots(rows=1, cols=2, column_widths=[0.36, 0.64], horizontal_spacing=0.08)
    arrows = (
        (0, FIRST, "3 at 0°", BLUE),
        (FIRST, FIRST + SECOND, "4 at -90°", ORANGE),
        (0, FIRST + SECOND, "sum", RED),
    )
    for start, stop, name, color in arrows:
        fig.add_trace(_arrow(start, stop, name, color), row=1, col=1)
    _label(fig, 1.5 + 0j, "3", yshift=14, xshift=0)
    _label(fig, 3 - 2j, "4")
    _label(fig, 1.2 - 2j, "5", xanchor="right", xshift=0)
    degrees = np.arange(0, 541)
    turning = np.exp(1j * np.radians(degrees))
    waves = (
        (FIRST, "3 cos θ", BLUE, 2),
        (SECOND, "4 cos(θ - 90°)", ORANGE, 2),
        (FIRST + SECOND, "the sum", RED, 3.5),
    )
    for a, name, color, width in waves:
        wave = go.Scatter(
            x=degrees,
            y=np.real(a * turning),
            name=name,
            line={"color": color, "width": width, "simplify": False},
        )
        fig.add_trace(wave, row=1, col=2)
    fig.add_shape(
        type="line",
        x0=53.13,
        x1=53.13,
        y0=-5.6,
        y1=5.6,
        line={"color": GRAY, "width": 1, "dash": "dash"},
        row=1,
        col=2,
    )
    fig.update_xaxes(range=[-1.5, 4.5], dtick=1, title_text="real", row=1, col=1)
    fig.update_yaxes(range=[-5.4, 1.4], dtick=1, title_text="imaginary", row=1, col=1)
    fig.update_yaxes(scaleanchor="x", row=1, col=1)
    fig.update_xaxes(dtick=90, title_text="θ (degrees)", row=1, col=2)
    fig.update_yaxes(range=[-5.6, 5.6], dtick=5, row=1, col=2)
    legend = {"orientation": "h", "x": 0.68, "xanchor": "center", "y": 1.13}
    return fig.update_layout(LAYOUT, width=1050, height=430, legend=legend)


# --- The average of a turning point ---
def average_of_a_turn(seed: int) -> go.Figure:
    """Points spread over a whole turn, over half a turn, and one full turn apart."""
    del seed
    cases = (
        ("5 samples in one turn", np.exp(2j * np.pi * np.arange(5) / 5)),
        ("half a turn, many samples", np.exp(1j * np.pi * (np.arange(60) + 0.5) / 60)),
        ("a full turn at every step", np.ones(5, dtype=complex)),
    )
    fig = make_subplots(rows=1, cols=3, subplot_titles=[c[0] for c in cases])
    for col, (_, z) in enumerate(cases, start=1):
        center = np.array([z.mean()], dtype=complex)
        for trace in (
            _path(CIRCLE, "circle", "lightgray"),
            _path(z, "points", BLUE, mode="markers", marker={"size": 10, "color": BLUE}),
            _path(
                center,
                "average",
                RED,
                mode="markers",
                marker={"size": 15, "symbol": "x", "color": RED},
            ),
        ):
            fig.add_trace(trace.update(showlegend=col == 1 and trace.name != "circle"), 1, col)
    complex_plane(fig, 1.25, cols=3)
    legend = {"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.14}
    return fig.update_layout(LAYOUT, width=1100, height=430, legend=legend)


# --- Beats ---
BEAT_LOW, BEAT_HIGH = 110.0, 116.0  # Hz


def beats(seed: int) -> go.Figure:
    """110 Hz plus 116 Hz for half a second, with the length of the sum of the two phasors."""
    del seed
    t = np.linspace(0, 0.5, 6001)
    phasor = np.exp(2j * np.pi * BEAT_LOW * t) + np.exp(2j * np.pi * BEAT_HIGH * t)
    envelope = np.abs(phasor)
    fig = go.Figure()
    thin = {"color": BLUE, "width": 1, "simplify": False}
    fig.add_trace(go.Scatter(x=t, y=np.real(phasor), name="sum", line=thin))
    red = {"color": RED, "width": 3, "simplify": False}
    fig.add_trace(go.Scatter(x=t, y=envelope, name="length of the sum", line=red))
    fig.add_trace(go.Scatter(x=t, y=-envelope, name="", line=red, showlegend=False))
    fig.update_xaxes(title_text="time (s)", dtick=1 / 12, tickformat=".2f")
    fig.update_yaxes(tickvals=[-2, 0, 2])
    legend = {"orientation": "h", "x": 0.5, "xanchor": "center", "y": 1.12}
    return fig.update_layout(LAYOUT, width=1050, height=360, legend=legend)


FIGURES: dict[str, FigureSpec] = {
    "rotation-to-waves": FigureSpec(rotation_to_waves, DOC),
    "multiply-is-turn": FigureSpec(multiply_is_turn, DOC),
    "taylor-path": FigureSpec(taylor_path, DOC),
    "two-phasors": FigureSpec(two_phasors, DOC),
    "adding-phasors": FigureSpec(adding_phasors, DOC),
    "average-of-a-turn": FigureSpec(average_of_a_turn, DOC),
    "beats": FigureSpec(beats, DOC),
}
