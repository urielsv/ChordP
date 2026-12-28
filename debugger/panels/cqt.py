"""The CQT stage's panels: spectrogram, A/B view and waterfall."""

from typing import Any

from dash import dcc, html

from chordp.dsp.cqt import CqtConfig
from debugger.figures.cqt import cqt_ab_figure, cqt_figure, cqt_waterfall_figure
from debugger.flags import Flag
from debugger.panels.common import Context, Panel, Slot, clip
from debugger.panels.stft import metrics_text
from debugger.settings import SAMPLE_RATE, Settings

CQT_GRAPH_ID = "cqt-graph"
CQT_AB_GRAPH_ID = "cqt-ab-graph"
CQT_WATERFALL_GRAPH_ID = "cqt-waterfall-graph"

BINS_CHOICES = ("12", "24", "36", "48")
# 690 frames of the 2 s clip. The direct version does one sum per bin and frame, which takes about
# a second at this hop and grows as 1 / hop.
MIN_HOP = 64


def _bins_flag(key: str, view: str) -> Flag:
    default = str(CqtConfig().bins_per_octave)
    return Flag(key, f"{view}: bins per octave", BINS_CHOICES, default)


def to_cqt_config(settings: Settings, bins_per_octave: str) -> CqtConfig:
    """The page's hop and window, with the CQT's own default hop (`n_fft` plays no part)."""
    hop = CqtConfig().hop_length if settings.hop is None else settings.hop
    if hop < MIN_HOP:
        raise ValueError(f"the CQT views need a hop of at least {MIN_HOP}, got {hop}")
    return CqtConfig(bins_per_octave=int(bins_per_octave), hop_length=hop, window=settings.window)


def render_cqt(settings: Settings, context: Context) -> tuple[Any, ...]:
    config = to_cqt_config(settings, context.choice("cqt-bins"))
    fig = cqt_figure(clip(settings), SAMPLE_RATE, context.implementation("cqt-impl"), config)
    return (fig,)


def render_cqt_ab(settings: Settings, context: Context) -> tuple[Any, ...]:
    fig, metrics = cqt_ab_figure(
        clip(settings),
        SAMPLE_RATE,
        context.implementation("cqt-ab-a"),
        context.implementation("cqt-ab-b"),
        to_cqt_config(settings, context.choice("cqt-ab-bins")),
        names=(context.choice("cqt-ab-a"), context.choice("cqt-ab-b")),
    )
    return fig, metrics_text(metrics)


def render_cqt_waterfall(settings: Settings, context: Context) -> tuple[Any, ...]:
    config = to_cqt_config(settings, context.choice("cqt-waterfall-bins"))
    cqt_impl = context.implementation("cqt-waterfall-impl")
    fig = cqt_waterfall_figure(clip(settings), SAMPLE_RATE, cqt_impl, config)
    if context.time_range is not None:
        fig.update_layout(scene_xaxis={"range": list(context.time_range)})
    return (fig,)


def _graph(graph_id: str) -> Any:
    return dcc.Graph(id=graph_id, config={"displaylogo": False})


PANELS = (
    Panel(
        id="cqt",
        title="CQT",
        order=500,
        body=lambda: [
            html.H3("CQT (outside the dotted lines, windows hang over the edge of the clip)"),
            html.P(
                "The top bin is the last one whose main lobe ends below the Nyquist frequency "
                "(10.6 kHz with Hann). A wider main lobe or fewer bins per octave end it sooner."
            ),
            _graph(CQT_GRAPH_ID),
        ],
        outputs=((CQT_GRAPH_ID, "figure"),),
        render=render_cqt,
        slots=(Slot("cqt-impl", "CQT", "cqt"),),
        options=(_bins_flag("cqt-bins", "CQT"),),
    ),
    Panel(
        id="cqt-ab",
        title="CQT A/B",
        order=510,
        body=lambda: [
            html.H3("CQT A/B: A against B"),
            html.Pre(id="cqt-metrics"),
            _graph(CQT_AB_GRAPH_ID),
        ],
        outputs=((CQT_AB_GRAPH_ID, "figure"), ("cqt-metrics", "children")),
        render=render_cqt_ab,
        slots=(
            Slot("cqt-ab-a", "CQT A/B: A", "cqt"),
            Slot("cqt-ab-b", "CQT A/B: B", "cqt", oracle=True),
        ),
        options=(_bins_flag("cqt-ab-bins", "CQT A/B"),),
    ),
    Panel(
        id="cqt-waterfall",
        title="CQT waterfall",
        order=520,
        body=lambda: [
            html.H3("CQT waterfall (follows the time range of the waveform)"),
            _graph(CQT_WATERFALL_GRAPH_ID),
        ],
        outputs=((CQT_WATERFALL_GRAPH_ID, "figure"),),
        render=render_cqt_waterfall,
        slots=(Slot("cqt-waterfall-impl", "CQT waterfall", "cqt"),),
        options=(_bins_flag("cqt-waterfall-bins", "CQT waterfall"),),
        graphs_3d=(CQT_WATERFALL_GRAPH_ID,),
    ),
)
