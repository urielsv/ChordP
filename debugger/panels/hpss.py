"""The HPSS stage's panels: the two parts with their players, and the A/B view."""

from collections.abc import Sequence
from typing import Any

import numpy as np
from dash import dcc, html

from chordp.dsp.hpss import HpssConfig, HpssParts
from chordp.dsp.istft import noise_gain
from chordp.dsp.stft import ComplexArray, RealArray, StftConfig
from debugger.analysis import wav_data_uri
from debugger.composition.stft import OUR_STFT
from debugger.figures.hpss import parts_figure
from debugger.figures.stft import ab_figure
from debugger.flags import Flag, NumberFlag
from debugger.panels.common import Context, Panel, Slot, clip
from debugger.panels.stft import metrics_text
from debugger.settings import SAMPLE_RATE, Settings, to_stft_config

HPSS_GRAPH_ID = "hpss-graph"
HPSS_AB_GRAPH_ID = "hpss-ab-view"
PART_NAMES = ("harmonic", "percussive")
# Above this `noise_gain` the panel warns. A hop of n_fft // 2 with Hann has 1.4.
LOUD_NOISE_GAIN = 10.0

_DEFAULT = HpssConfig()
# The order of the arguments of `HpssConfig`.
HPSS_OPTIONS = (
    NumberFlag(
        "hpss-kernel-harmonic",
        "Harmonic kernel (frames)",
        1,
        101,
        2,
        _DEFAULT.kernel_harmonic,
        integer=True,
    ),
    NumberFlag(
        "hpss-kernel-percussive",
        "Percussive kernel (bins)",
        1,
        101,
        2,
        _DEFAULT.kernel_percussive,
        integer=True,
    ),
    NumberFlag("hpss-power", "Mask power", 0.5, 20.0, 0.5, _DEFAULT.power),
    NumberFlag("hpss-margin", "Margin", 1.0, 10.0, 0.5, _DEFAULT.margin),
)


def _config(values: Sequence[int | float | None]) -> HpssConfig:
    """`values` in the order of `HPSS_OPTIONS`; None (a blank box) means the default."""
    kh, kp, power, margin = (
        flag.default if value is None else value
        for flag, value in zip(HPSS_OPTIONS, values, strict=True)
    )
    # `NumberFlag` already gives ints for the kernels and floats for the rest; none has a blank
    # default, so `or 0` never applies and only tells the type checker so.
    return HpssConfig(int(kh or 0), int(kp or 0), float(power or 0), float(margin or 0))


def _players(audio: Sequence[RealArray]) -> tuple[list[str], str]:
    """The parts as WAV data URIs, with one shared gain so their loudness stays comparable."""
    peak = max(float(np.abs(y).max(initial=0.0)) for y in audio)
    gain = 1.0 / peak if peak > 1.0 else 1.0
    note = f"players scaled by {gain:.2f} to avoid clipping" if gain < 1.0 else ""
    return [wav_data_uri(np.clip(y * gain, -1.0, 1.0), SAMPLE_RATE) for y in audio], note


def render_hpss(settings: Settings, context: Context) -> tuple[Any, ...]:
    stft_config = to_stft_config(settings)
    config = _config([context.number(flag.key) for flag in HPSS_OPTIONS])
    y = clip(settings)
    spec = context.implementation("hpss-stft")(y, SAMPLE_RATE, stft_config)
    parts: HpssParts = context.implementation("hpss-impl")(spec, SAMPLE_RATE, config)
    invert = context.implementation("hpss-istft")
    audio = [invert(part, SAMPLE_RATE, stft_config, len(y)) for part in parts]

    missing = y - audio[0] - audio[1]
    share = float(np.sum(missing**2) / (np.sum(y**2) or 1.0))
    sources, note = _players(audio)
    readout = (
        f"clip - (harmonic + percussive): max {np.abs(missing).max():.3e}, "
        f"{100 * share:.2f} % of the clip's energy"
    )
    gain = noise_gain(stft_config)
    if gain > LOUD_NOISE_GAIN:
        # librosa inverts a gap without complaint, leaving those samples undivided.
        size = f"up to {gain:.0f} times" if np.isfinite(gain) else "without limit"
        note = "   ".join(
            filter(None, (note, f"this hop amplifies errors near the frame edges {size}"))
        )
    fig = parts_figure(spec, parts, SAMPLE_RATE, stft_config)
    if context.turned_on and context.time_range is not None:
        fig.update_xaxes(range=list(context.time_range))
    return (fig, *sources, "   ".join(filter(None, (readout, note))))


def render_hpss_ab(settings: Settings, context: Context) -> tuple[Any, ...]:
    stft_config = to_stft_config(settings)
    config = _config(
        [flag.from_control(v) for flag, v in zip(HPSS_OPTIONS, context.inputs, strict=True)]
    )
    y = clip(settings)
    which = PART_NAMES.index(context.choice("hpss-ab-part"))
    names = [context.choice(f"hpss-ab-{side}") for side in ("a", "b")]
    parts: dict[str, ComplexArray] = {}  # `ab_figure` runs A and B; keep them to invert below

    def separate(side: str) -> Any:
        def run(y: RealArray, sr: int, stft_config: StftConfig) -> ComplexArray:
            spec = OUR_STFT(y, sr, stft_config)
            parts[side] = context.implementation(f"hpss-ab-{side}")(spec, sr, config)[which]
            return parts[side]

        return run

    fig, metrics = ab_figure(
        y,
        SAMPLE_RATE,
        separate("a"),
        separate("b"),
        stft_config,
        names=(f"A: {names[0]}", f"B: {names[1]}"),
    )
    audio = [
        context.implementation(f"hpss-ab-istft-{side}")(
            parts[side], SAMPLE_RATE, stft_config, len(y)
        )
        for side in ("a", "b")
    ]
    difference = float(np.abs(audio[0] - audio[1]).max())
    return fig, f"{metrics_text(metrics)}\nafter the inverse STFT: max error {difference:.3e}"


def _body() -> list[Any]:
    players = [
        html.Div(
            [
                html.Span(f"{name} part", className="label"),
                html.Audio(id=f"hpss-audio-{name}", controls=True, style={"width": "100%"}),
            ]
        )
        for name in PART_NAMES
    ]
    return [
        html.H3("Harmonic/percussive separation"),
        html.Pre(id="hpss-readout"),
        *players,
        dcc.Graph(id=HPSS_GRAPH_ID, config={"displaylogo": False}),
    ]


PANELS = (
    Panel(
        id="hpss",
        title="HPSS",
        order=500,
        body=_body,
        outputs=(
            (HPSS_GRAPH_ID, "figure"),
            *((f"hpss-audio-{name}", "src") for name in PART_NAMES),
            ("hpss-readout", "children"),
        ),
        render=render_hpss,
        slots=(
            Slot("hpss-stft", "HPSS: STFT", "stft"),
            Slot("hpss-impl", "HPSS implementation", "hpss"),
            Slot("hpss-istft", "HPSS: inverse STFT", "istft"),
        ),
        options=HPSS_OPTIONS,
    ),
    Panel(
        id="hpss-ab",
        title="HPSS A/B",
        order=510,
        body=lambda: [
            html.H3("HPSS A/B: one part, A against B"),
            html.Pre(id="hpss-ab-readout"),
            dcc.Graph(id=HPSS_AB_GRAPH_ID, config={"displaylogo": False}),
        ],
        outputs=((HPSS_AB_GRAPH_ID, "figure"), ("hpss-ab-readout", "children")),
        render=render_hpss_ab,
        # The same kernel, power and margin as the HPSS panel.
        inputs=tuple((flag.component_id, "value") for flag in HPSS_OPTIONS),
        slots=(
            Slot("hpss-ab-a", "HPSS A/B: HPSS A", "hpss"),
            Slot("hpss-ab-b", "HPSS A/B: HPSS B", "hpss", oracle=True),
            Slot("hpss-ab-istft-a", "HPSS A/B: inverse STFT A", "istft"),
            Slot("hpss-ab-istft-b", "HPSS A/B: inverse STFT B", "istft", oracle=True),
        ),
        options=(Flag("hpss-ab-part", "HPSS A/B: part", PART_NAMES, PART_NAMES[0]),),
    ),
)
