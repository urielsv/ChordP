"""The 2D to 3D time-range sync: the plain function behind the callback, and the waterfall."""

from typing import Any

import numpy as np
from dash import Patch

from chordp.dsp.stft import StftConfig, stft
from debugger.analysis import MAX_WATERFALL_CELLS, downsample_heatmap
from debugger.app import build_app
from debugger.composition import ORACLE_STFT, OUR_STFT
from debugger.figures import FIGURES
from debugger.figures.stft import WATERFALL_MAX_HZ, waterfall_figure
from debugger.panels import collect_panels
from debugger.panels.common import Context
from debugger.panels.dft import HELIX_GRAPH_ID
from debugger.panels.stft import WATERFALL_GRAPH_ID, render_waterfall
from debugger.settings import Settings
from debugger.sync import time_range_patch

SYNCED_3D_GRAPHS = [g for panel in collect_panels() for g in panel.graphs_3d]


def _ops(patch: Patch) -> list[tuple[tuple[str, ...], object]]:
    return [(tuple(op["location"]), op["params"]["value"]) for op in patch._operations]  # pyright: ignore


def test_a_zoomed_range_sets_the_scene_time_axis() -> None:
    assert _ops(time_range_patch((0.5, 1.25))) == [
        (("layout", "scene", "xaxis", "range"), [0.5, 1.25]),
        (("layout", "scene", "xaxis", "autorange"), False),
    ]


def test_the_range_from_a_json_store_is_a_list() -> None:
    assert _ops(time_range_patch([0.0, 2.0]))[0][1] == [0.0, 2.0]  # type: ignore[arg-type]


def test_no_range_resets_the_scene_to_autorange() -> None:
    assert _ops(time_range_patch(None)) == [
        (("layout", "scene", "xaxis", "range"), None),
        (("layout", "scene", "xaxis", "autorange"), True),
    ]


def test_the_waterfall_follows_the_time_range() -> None:
    assert WATERFALL_GRAPH_ID in SYNCED_3D_GRAPHS


def test_the_waterfall_cap_is_the_documented_one() -> None:
    assert MAX_WATERFALL_CELLS == 20_000


def test_the_waterfall_is_capped_and_keeps_the_peak() -> None:
    x, y = np.arange(400.0), np.arange(1025.0)
    z = np.zeros((1025, 400))
    z[500, 200] = 7.0
    _, _, zo = downsample_heatmap(x, y, z, MAX_WATERFALL_CELLS)
    assert zo.size <= MAX_WATERFALL_CELLS
    assert zo.max() == 7.0


def test_the_default_waterfall_is_under_the_cap_and_time_is_on_x() -> None:
    (fig,) = render_waterfall(Settings(), Context(OUR_STFT, ORACLE_STFT))
    surface: Any = fig.data[0]
    assert surface.type == "surface"
    z = np.asarray(surface.z)
    assert z.size <= MAX_WATERFALL_CELLS
    assert z.shape == (len(surface.y), len(surface.x))
    assert max(surface.x) <= 2.0 + 1e-9  # seconds
    assert max(surface.y) <= WATERFALL_MAX_HZ


def test_a_finer_hop_is_pooled_under_the_cap() -> None:
    y = np.sin(2 * np.pi * 440.0 * np.arange(44_100) / 22_050)
    surface: Any = waterfall_figure(y, 22_050, stft, StftConfig(n_fft=2048, hop_length=64)).data[0]
    z = np.asarray(surface.z)
    assert 0 < z.size <= MAX_WATERFALL_CELLS
    assert z.shape == (len(surface.y), len(surface.x))


def test_the_waterfall_is_registered_for_export() -> None:
    assert FIGURES["stft-waterfall"].doc == "04-time-frequency-uncertainty"
    assert FIGURES["stft-waterfall"].builder(0).to_dict()["data"][0]["type"] == "surface"


def test_the_waterfall_builder_uses_the_injected_stft() -> None:
    calls: list[int] = []

    def spy(y, sr, config):  # type: ignore[no-untyped-def]
        calls.append(1)
        return stft(y, sr, config)

    waterfall_figure(np.sin(np.arange(4000) / 10.0), 8000, spy, StftConfig(n_fft=512))
    assert calls == [1]


def test_every_synced_graph_is_in_the_layout() -> None:
    app = build_app(ours=stft, oracle=stft)
    ids = {c.id for c in app.layout._traverse() if getattr(c, "id", None)}  # pyright: ignore
    assert set(SYNCED_3D_GRAPHS) <= ids


def test_the_helix_follows_the_time_range_too() -> None:
    assert HELIX_GRAPH_ID in SYNCED_3D_GRAPHS
    app = build_app(ours=stft, oracle=stft)
    (sync,) = (cb for cb in app.callback_map.values() if cb["inputs"][0]["id"] == "time-range")
    targets = {out.component_id for out in sync["output"]}
    assert {WATERFALL_GRAPH_ID, HELIX_GRAPH_ID} <= targets
