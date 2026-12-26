"""Sound, pitch and decibels (chapter 01): a wave in air, the frets, string modes, 12 notes.

Every figure here is deterministic, apart from the scatter of the dots in `pressure_wave`.
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from chordp.synth.strings import midi_to_hz
from debugger.figures.common import AQUA, BLUE, GRAY, ORANGE, FigureSpec

DOC = "01-sound-pitch-and-decibels"
LOW_E, HIGH_E = float(midi_to_hz(40)), float(midi_to_hz(64))
SPEED_OF_SOUND = 343.0  # m/s, air at 20 °C

LAYOUT = {
    "template": "plotly_white",
    "margin": {"l": 60, "r": 20, "t": 40, "b": 50},
    "legend": {"orientation": "h", "y": -0.18, "x": 0.5, "xanchor": "center"},
}


def _line(color: str, width: float = 2.5, dash: str | None = None) -> dict[str, object]:
    return {"color": color, "width": width, "dash": dash, "simplify": False}


def _mark(fig: go.Figure, x: float, y: tuple[float, float], row: int) -> None:
    """A thin dashed vertical line across one row."""
    line = {"color": GRAY, "width": 1, "dash": "dash"}
    fig.add_shape(type="line", x0=x, x1=x, y0=y[0], y1=y[1], line=line, row=row, col=1)


# --- A sound wave, seen from the side ---
WAVE_FREQ = 110.0  # Hz, the open A string
DOT_SHIFT = 0.45  # m, how far the dots move. About a million times more than in a real sound.


def pressure_wave(seed: int) -> go.Figure:
    """Air as dots, with the displacement and the pressure under it. The seed scatters the dots."""
    rng = np.random.default_rng(seed)
    wavelength = SPEED_OF_SOUND / WAVE_FREQ
    k = 2 * np.pi / wavelength
    home = rng.uniform(-DOT_SHIFT, 2 * wavelength + DOT_SHIFT, 2600)
    x = np.linspace(0, 2 * wavelength, 721)
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.35, 0.65],
        vertical_spacing=0.06,
        subplot_titles=("the air at one instant", ""),
    )
    dots = go.Scatter(
        x=home + DOT_SHIFT * np.sin(k * home),
        y=rng.uniform(0, 1, home.size),
        mode="markers",
        name="air",
        marker={"size": 3, "color": "#404040"},
        showlegend=False,
    )
    fig.add_trace(dots, row=1, col=1)
    # The pressure rises where the displacement falls along x: neighbours come closer.
    for y, name, line in (
        (-np.cos(k * x), "pressure change", _line(BLUE, 3)),
        (np.sin(k * x), "how far the air has moved", _line(ORANGE, 2, "dash")),
    ):
        fig.add_trace(go.Scatter(x=x, y=y, name=name, mode="lines", line=line), row=2, col=1)
    fig.update_xaxes(range=[0, 2 * wavelength])
    fig.update_xaxes(title_text="position (m), for a 110 Hz tone", row=2, col=1)
    fig.update_yaxes(visible=False, row=1, col=1)
    fig.update_yaxes(tickvals=[-1, 0, 1], ticktext=["lowest", "0", "highest"], row=2, col=1)
    return fig.update_layout(LAYOUT, width=1000, height=480)


# --- The same frets on two scales ---
def guitar_frequencies(seed: int) -> go.Figure:
    """Frets 0 to 12 of both E strings, in hertz on an even axis and on a logarithmic one.

    Deterministic; the seed is unused.
    """
    del seed
    frets = np.arange(13)
    titles = ("one step = the same number of hertz", "one step = the same ratio")
    fig = make_subplots(rows=2, cols=1, subplot_titles=titles, vertical_spacing=0.3)
    for row in (1, 2):
        for name, open_string, color in (("low", LOW_E, BLUE), ("high", HIGH_E, ORANGE)):
            fig.add_trace(
                go.Scatter(
                    x=open_string * 2 ** (frets / 12),
                    y=[name] * frets.size,
                    name=f"{name} E string",
                    mode="markers",
                    marker={"size": 11, "color": color, "symbol": "line-ns", "line_width": 3}
                    | {"line_color": color},
                    showlegend=False,
                ),
                row=row,
                col=1,
            )
    ticks = LOW_E * 2.0 ** np.arange(4)
    fig.update_xaxes(range=[0, 700], row=1, col=1, title_text="frequency (Hz)")
    fig.update_xaxes(
        type="log",
        range=[np.log10(LOW_E) - 0.05, np.log10(ticks[-1]) + 0.05],
        tickvals=ticks,
        ticktext=[f"{f:.0f}" for f in ticks],
        title_text="frequency (Hz), doubling at each mark",
        row=2,
        col=1,
    )
    fig.update_yaxes(ticktext=["low E", "high E"], tickvals=["low", "high"], range=[-0.6, 1.6])
    return fig.update_layout(LAYOUT, width=1000, height=400)


# --- The ways a string can vibrate ---
TOUCH_FRETS = (12, 7, 5)


def string_modes(seed: int) -> go.Figure:
    """The first four modes of a string, with the places over frets 12, 7 and 5 marked.

    Deterministic; the seed is unused.
    """
    del seed
    x = np.linspace(0, 1, 481)
    titles = [f"n = {n}: {n * LOW_E:.1f} Hz" for n in range(1, 5)]
    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True, subplot_titles=titles, vertical_spacing=0.07
    )
    for n in range(1, 5):
        shape = np.sin(n * np.pi * x)
        nodes = np.arange(n + 1) / n
        traces = (
            go.Scatter(x=x, y=shape, name="one extreme", mode="lines", line=_line(BLUE)),
            go.Scatter(x=x, y=-shape, name="the other", mode="lines", line=_line(BLUE, 1.5, "dot")),
            go.Scatter(
                x=nodes,
                y=0 * nodes,
                name="node (never moves)",
                mode="markers",
                marker={"size": 11, "color": ORANGE},
            ),
        )
        for trace in traces:
            fig.add_trace(trace.update(showlegend=n == 1), row=n, col=1)
        for fret in TOUCH_FRETS:
            _mark(fig, 1 - 2 ** (-fret / 12), (-1.2, 1.2), n)
    for fret in TOUCH_FRETS:
        where = 1 - 2 ** (-fret / 12)
        fig.add_annotation(x=where, y=1.06, yref="paper", text=f"fret {fret}", showarrow=False)
    fig.update_yaxes(visible=False, range=[-1.2, 1.2])
    fig.update_xaxes(showgrid=False, range=[-0.02, 1.02])
    fig.update_xaxes(tickvals=[0, 1], ticktext=["nut", "bridge"], row=4, col=1)
    # Titles on the right, out of the way of the fret labels.
    fig.for_each_annotation(lambda a: a.update(x=0.99, xanchor="right"), {"xref": "paper"})
    return fig.update_layout(LAYOUT, width=900, height=620, legend_y=-0.08)


# --- Why twelve notes ---
def fifth_error(notes: int) -> float:
    """Distance in cents from the ratio 3/2 to the nearest of `notes` equal steps per octave."""
    pure = 1200 * float(np.log2(1.5))
    step = 1200 / notes
    return abs(round(pure / step) * step - pure)


def why_twelve(seed: int) -> go.Figure:
    """The error of the best fifth against the number of notes. Deterministic; seed unused."""
    del seed
    notes = np.arange(5, 54)
    errors = np.array([fifth_error(int(n)) for n in notes])
    fig = go.Figure()
    for chosen, color in ((False, BLUE), (True, ORANGE)):
        pick = np.isin(notes, (12, 41, 53)) == chosen
        fig.add_trace(
            go.Bar(x=notes[pick], y=errors[pick], marker_color=color, showlegend=False, width=0.7)
        )
        # The same values as a line without marks, for reading and testing.
        fig.add_trace(
            go.Scatter(
                x=notes[pick],
                y=errors[pick],
                name="error",
                mode="text",
                text=[f"{e:.1f}" if chosen else "" for e in errors[pick]],
                textposition="top center",
                showlegend=False,
            )
        )
    fig.update_xaxes(title_text="equal notes in an octave", tickvals=[5, 7, 12, 19, 24, 31, 41, 53])
    fig.update_yaxes(title_text="error of the best fifth (cents)", range=[0, 110])
    return fig.update_layout(LAYOUT, width=1000, height=380)


# --- A note without its lowest partial ---
def missing_fundamental(seed: int) -> go.Figure:
    """Partials 1 to 8 of the low E, and the same without the first. Deterministic."""
    del seed
    t = np.arange(4096) / 4096 * 3 / LOW_E
    waves = {
        f"partials {first} to 8": sum(
            np.cos(2 * np.pi * n * LOW_E * t) / n for n in range(first, 9)
        )
        for first in (1, 2)
    }
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, subplot_titles=list(waves), vertical_spacing=0.12
    )
    for row, (name, y) in enumerate(waves.items(), start=1):
        fig.add_trace(
            go.Scatter(
                x=1000 * t, y=y, name=name, line=_line((BLUE, AQUA)[row - 1]), showlegend=False
            ),
            row=row,
            col=1,
        )
        for n in range(4):
            _mark(fig, 1000 * n / LOW_E, (-1.2, 2.9), row)
    fig.update_yaxes(showticklabels=False, title_text="pressure", range=[-1.2, 2.9])
    fig.update_xaxes(range=[-0.3, 3000 / LOW_E + 0.3])
    fig.update_xaxes(title_text="time (ms)", row=2, col=1)
    return fig.update_layout(LAYOUT, width=1000, height=440)


FIGURES: dict[str, FigureSpec] = {
    "pressure-wave": FigureSpec(pressure_wave, DOC),
    "guitar-frequencies": FigureSpec(guitar_frequencies, DOC),
    "string-modes": FigureSpec(string_modes, DOC),
    "why-twelve": FigureSpec(why_twelve, DOC),
    "missing-fundamental": FigureSpec(missing_fundamental, DOC),
}
