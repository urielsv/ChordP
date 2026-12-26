"""The STFT stage's panels: waveform and spectrogram, A/B view and waterfall."""

from typing import Any

from dash import dcc, html

from debugger.analysis import AbMetrics
from debugger.figures.stft import ab_figure, clip_figure, waterfall_figure
from debugger.panels.common import Context, Panel, Slot, clip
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
    fig = clip_figure(clip(settings), SAMPLE_RATE, context.implementation("stft-clip"), config)
    # Keeps the reader's zoom when a control changes the clip, so that the shared time range, which
    # is taken from this graph, stays the one on screen.
    fig.update_layout(uirevision="clip")
    if context.turned_on and context.time_range is not None:
        fig.update_xaxes(range=list(context.time_range))
    return (fig,)


def render_ab(settings: Settings, context: Context) -> tuple[Any, ...]:
    fig, metrics = ab_figure(
        clip(settings),
        SAMPLE_RATE,
        context.implementation("stft-ab-a"),
        context.implementation("stft-ab-b"),
        to_stft_config(settings),
        names=(context.choice("stft-ab-a"), context.choice("stft-ab-b")),
    )
    return fig, metrics_text(metrics)


def render_waterfall(settings: Settings, context: Context) -> tuple[Any, ...]:
    stft_impl = context.implementation("stft-waterfall")
    fig = waterfall_figure(clip(settings), SAMPLE_RATE, stft_impl, to_stft_config(settings))
    if context.time_range is not None:
        fig.update_layout(scene_xaxis={"range": list(context.time_range)})
    return (fig,)


PANELS = (
    Panel(
        id="clip",
        title="waveform and spectrogram",
        order=100,
        body=lambda: [_graph(CLIP_GRAPH_ID)],
        outputs=((CLIP_GRAPH_ID, "figure"),),
        render=render_clip,
        slots=(Slot("stft-clip", "Spectrogram STFT", "stft"),),
    ),
    Panel(
        id="ab",
        title="STFT A/B",
        order=200,
        body=lambda: [
            html.H3("STFT A/B: A against B"),
            html.Pre(id="metrics"),
            _graph(AB_GRAPH_ID),
        ],
        outputs=((AB_GRAPH_ID, "figure"), ("metrics", "children")),
        render=render_ab,
        slots=(
            Slot("stft-ab-a", "A/B view: STFT A", "stft"),
            Slot("stft-ab-b", "A/B view: STFT B", "stft", oracle=True),
        ),
    ),
    Panel(
        id="waterfall",
        title="waterfall",
        order=300,
        body=lambda: [
            html.H3("STFT waterfall (follows the time range of the views above)"),
            _graph(WATERFALL_GRAPH_ID),
        ],
        outputs=((WATERFALL_GRAPH_ID, "figure"),),
        render=render_waterfall,
        slots=(Slot("stft-waterfall", "Waterfall STFT", "stft"),),
        graphs_3d=(WATERFALL_GRAPH_ID,),
    ),
)
