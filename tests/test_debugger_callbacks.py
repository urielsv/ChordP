"""The callbacks as the browser calls them: requests to the Dash server."""

from typing import Any

import pytest
from dash import Dash

from debugger.app import build_app
from debugger.composition import load_registry
from debugger.panels import Panel, collect_panels


def _call(app: Dash, output_id: str, overrides: dict[str, Any], trigger: str) -> dict[str, Any]:
    """Run the callback that writes `output_id`, with the layout's values plus `overrides`."""
    layout = {c.id: c for c in app.layout._traverse() if getattr(c, "id", None)}  # pyright: ignore
    (key,) = (k for k in app.callback_map if f"{output_id}." in k and "@" not in k)
    spec = app.callback_map[key]

    def with_value(dep: dict[str, str]) -> dict[str, Any]:
        component = layout[dep["id"]]
        value = overrides.get(dep["id"], getattr(component, dep["property"], None))
        return {**dep, "value": value}

    outputs = [dict(zip(("id", "property"), (o.component_id, o.component_property), strict=True))
               for o in spec["output"]]  # fmt: skip
    body = {
        "output": key,
        "outputs": outputs,
        "inputs": [with_value(d) for d in spec["inputs"]],
        "state": [with_value(d) for d in spec["state"]],
        "changedPropIds": [f"{trigger}.value"],
    }
    response = app.server.test_client().post("/_dash-update-component", json=body)
    assert response.status_code == 200, response.data
    return response.get_json()["response"]


@pytest.mark.parametrize("panel", collect_panels(), ids=lambda panel: panel.id)
def test_every_panel_renders_through_its_callback(panel: Panel) -> None:
    app = build_app(load_registry())
    output_id, prop = panel.outputs[0]
    trigger = panel.inputs[0][0] if panel.inputs else "seed"
    response = _call(app, output_id, {}, trigger)
    assert response[output_id][prop]
    assert response[f"{panel.id}-error"] == {"children": ""}


def test_a_switched_off_panel_is_hidden_and_sends_no_figure() -> None:
    app = build_app(load_registry())
    response = _call(app, "helix-graph", {"flag-show-helix": []}, "flag-show-helix")
    assert response == {
        "panel-helix": {"style": {"display": "none"}},
        "helix-error": {"children": ""},
    }


def test_the_url_callback_writes_the_flags() -> None:
    app = build_app(load_registry())
    response = _call(app, "url", {"flag-stft-clip": "librosa"}, "flag-stft-clip")
    assert response["url"]["search"].endswith("&stft-clip=librosa")


def test_switching_a_panel_on_passes_the_shared_time_range() -> None:
    app = build_app(load_registry())
    overrides = {"time-range": [0.5, 1.0]}
    response = _call(app, "waterfall-graph", overrides, "flag-show-waterfall")
    scene = response["waterfall-graph"]["figure"]["layout"]["scene"]
    assert scene["xaxis"]["range"] == [0.5, 1.0]


def test_the_app_ignores_its_own_write_to_the_url() -> None:
    app = build_app(load_registry())
    written = _call(app, "url", {}, "seed")["written-query"]["data"]
    (key,) = (k for k in app.callback_map if "synth.value" in k and "@" not in k)
    body = {
        "output": key,
        "outputs": [
            {"id": o.component_id, "property": o.component_property}
            for o in app.callback_map[key]["output"]
        ],
        "inputs": [{"id": "url", "property": "search", "value": written}],
        "state": [{"id": "written-query", "property": "data", "value": written}],
        "changedPropIds": ["url.search"],
    }
    response = app.server.test_client().post("/_dash-update-component", json=body)
    assert response.status_code == 204  # Dash's "no update"
