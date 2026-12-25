"""The STFT stage's panels: waveform and spectrogram, A/B view and waterfall."""

from typing import Any

from dash import dcc, html

from debugger.analysis import AbMetrics
from debugger.figures.stft import ab_figure, clip_figure, waterfall_figure
from debugger.panels.common import Context, Panel, clip
from debugger.settings import SAMPLE_RATE, Settings, to_stft_config

CLIP_GRAPH_ID = "clip-graph"
AB_GRAPH_ID = "ab-graph"
WATERFALL_GRAPH_ID = "waterfall-graph"


def _graph(graph_id: str) -> Any:
    return dcc.Graph(id=graph_id, config={"displaylogo": False})


def metrics_text(m: AbMetrics) -> str:
    return (
        f"max error {m.max_error:.3e}   RMS error {m.rms_error:.3e}   "
        f"correlation {m.correlation:.12f}"
    )


def render_clip(settings: Settings, context: Context) -> tuple[Any, ...]:
    config = to_stft_config(settings)
    return (clip_figure(clip(settings), SAMPLE_RATE, context.ours, config),)


def render_ab(settings: Settings, context: Context) -> tuple[Any, ...]:
    config = to_stft_config(settings)
    fig, metrics = ab_figure(clip(settings), SAMPLE_RATE, context.ours, context.oracle, config)
    return fig, metrics_text(metrics)


def render_waterfall(settings: Settings, context: Context) -> tuple[Any, ...]:
    config = to_stft_config(settings)
    return (waterfall_figure(clip(settings), SAMPLE_RATE, context.ours, config),)


PANELS = (
    Panel(
        id="clip",
        order=100,
        body=lambda: [_graph(CLIP_GRAPH_ID)],
        outputs=((CLIP_GRAPH_ID, "figure"),),
        render=render_clip,
    ),
    Panel(
        id="ab",
        order=200,
        body=lambda: [
            html.H3("STFT A/B: ours against the oracle"),
            html.Pre(id="metrics"),
            _graph(AB_GRAPH_ID),
        ],
        outputs=((AB_GRAPH_ID, "figure"), ("metrics", "children")),
        render=render_ab,
    ),
    Panel(
        id="waterfall",
        order=300,
        body=lambda: [
            html.H3("STFT waterfall (follows the time range of the views above)"),
            _graph(WATERFALL_GRAPH_ID),
        ],
        outputs=((WATERFALL_GRAPH_ID, "figure"),),
        render=render_waterfall,
        graphs_3d=(WATERFALL_GRAPH_ID,),
    ),
)
