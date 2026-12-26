"""The DFT stage's panel: the phasor helix."""

from typing import Any

import plotly.graph_objects as go
from dash import dcc, html

from debugger.analysis import helix
from debugger.figures.dft import HELIX_FREQ_RANGE, helix_figure
from debugger.panels.common import Context, Panel, clip
from debugger.settings import SAMPLE_RATE, Settings

HELIX_GRAPH_ID = "helix-graph"
HELIX_DEFAULT_FREQ = 110.0  # Hz. A2, which the default chord does not contain.
HELIX_STEP = 0.5  # Hz


def render_helix(
    settings: Settings, f: float, time_range: list[float] | None = None
) -> tuple[go.Figure, str]:
    """The helix figure at `f` Hz and its readout. Raises ValueError on invalid settings.

    A new figure replaces the scene, so it starts on the shared `time_range` (if any) instead of
    the full clip.
    """
    y = clip(settings)
    magnitude = helix(y, SAMPLE_RATE, f).magnitude
    fig = helix_figure(y, SAMPLE_RATE, f)
    if time_range is not None:
        fig.update_layout(scene_xaxis={"range": list(time_range)})
    return (
        fig,
        f"probe {f:g} Hz: distance of the center of mass from the time axis = {magnitude:.5f}",
    )


def _render(settings: Settings, context: Context) -> tuple[Any, ...]:
    return render_helix(settings, float(context.inputs[0]), context.time_range)


def _body() -> list[Any]:
    return [
        html.H3("Phasor helix: the clip times exp(-i 2 pi f t)"),
        dcc.Slider(
            HELIX_FREQ_RANGE[0],
            HELIX_FREQ_RANGE[1],
            HELIX_STEP,
            value=HELIX_DEFAULT_FREQ,
            id="helix-freq",
            marks={int(m): f"{int(m)} Hz" for m in (100, 200, 400, 600, 800, 1000)},
            tooltip={"placement": "bottom", "always_visible": True},
            updatemode="mouseup",
        ),
        html.Pre(id="helix-readout"),
        dcc.Graph(id=HELIX_GRAPH_ID, config={"displaylogo": False}, style={"height": "600px"}),
    ]


PANELS = (
    Panel(
        id="helix",
        title="phasor helix",
        order=400,
        body=_body,
        outputs=((HELIX_GRAPH_ID, "figure"), ("helix-readout", "children")),
        render=_render,
        inputs=(("helix-freq", "value"),),
        graphs_3d=(HELIX_GRAPH_ID,),
    ),
)
