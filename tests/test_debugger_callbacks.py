"""The callbacks as the browser calls them: requests to the Dash server."""

import re
from graphlib import TopologicalSorter
from typing import Any

import pytest
from dash import Dash

from debugger.app import build_app
from debugger.composition import load_registry
from debugger.panels import Panel, collect_panels
from debugger.settings import Settings, to_query


def _call(app: Dash, output_id: str, overrides: dict[str, Any], trigger: str) -> dict[str, Any]:
    """Run the callback that writes `output_id`, with the layout's values plus `overrides`."""
    layout = {c.id: c for c in app.layout._traverse() if getattr(c, "id", None)}  # pyright: ignore
    (key,) = (k for k in app.callback_map if re.search(rf"(^|\.){output_id}\.", k) and "@" not in k)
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


@pytest.mark.parametrize("graph", ["waterfall-graph", "cqt-waterfall-graph"])
@pytest.mark.parametrize("trigger", ["seed", "flag-cqt-waterfall-bins"])
def test_a_waterfall_rendered_again_stays_on_the_shared_time_range(
    graph: str, trigger: str
) -> None:
    app = build_app(load_registry())
    response = _call(app, graph, {"time-range": [0.5, 1.0]}, trigger)
    assert response[graph]["figure"]["layout"]["scene"]["xaxis"]["range"] == [0.5, 1.0]


def test_the_waveform_keeps_its_zoom_when_it_is_rendered_again() -> None:
    """The shared time range is read from it, so the two cannot drift apart."""
    app = build_app(load_registry())
    layouts = [
        _call(app, "clip-graph", {"seed": seed}, "seed")["clip-graph"]["figure"]["layout"]
        for seed in (0, 1)
    ]
    assert layouts[0]["uirevision"] == layouts[1]["uirevision"] == "clip"


def _load(app: Dash, query: str | None, changed: list[str] | None = None) -> Any:
    """Run the URL callback as the browser does when it loads or navigates to `query`."""
    (key,) = (k for k in app.callback_map if "url.search" in k)
    spec = app.callback_map[key]
    body = {
        "output": key,
        "outputs": [
            {"id": o.component_id, "property": o.component_property} for o in spec["output"]
        ],
        "inputs": [{**d, "value": query if d["id"] == "url" else None} for d in spec["inputs"]],
        "state": [],
        "changedPropIds": ["url.search"] if changed is None else changed,
    }
    return app.server.test_client().post("/_dash-update-component", json=body)


def test_no_two_callbacks_form_a_cycle() -> None:
    # Dash allows a cycle only inside one callback, where it treats a property that is both an
    # input and an output as two. Across callbacks, debug mode reports "Circular Dependencies".
    graph: dict[str, set[str]] = {}
    for spec in build_app(load_registry()).callback_map.values():
        inputs = {f"{d['id']}.{d['property']}" for d in spec["inputs"]}
        outputs = spec["output"] if isinstance(spec["output"], list) else [spec["output"]]
        for output in outputs:
            name = f"{output.component_id}.{output.component_property}".split("@")[0]
            if name not in inputs:
                graph.setdefault(name, set()).update(inputs)
    TopologicalSorter(graph).prepare()  # raises CycleError


def test_a_shared_url_sets_the_controls_and_stays_as_it_is() -> None:
    app = build_app(load_registry())
    query = to_query(Settings(seed=7, flags=(("stft-clip", "librosa"),)))
    response = _load(app, query).get_json()["response"]
    assert response["seed"] == {"value": 7}
    assert response["flag-stft-clip"] == {"value": "librosa"}
    assert response["notice"] == {"children": ""}
    assert "url" not in response


def test_a_url_with_an_unknown_flag_value_is_rewritten_without_it() -> None:
    response = _load(build_app(load_registry()), "?seed=3&stft-clip=nope").get_json()["response"]
    assert "stft-clip" in response["notice"]["children"]
    assert response["url"]["search"] == to_query(Settings(seed=3))


def test_nothing_is_written_before_the_url_is_known() -> None:
    assert _load(build_app(load_registry()), None, changed=[]).status_code == 204


def test_a_changed_control_writes_the_url_and_no_control() -> None:
    app = build_app(load_registry())
    response = _call(app, "url", {"seed": 5}, "seed")
    assert response == {
        "url": {"search": to_query(Settings(seed=5))},
        "error": {"children": ""},
    }
