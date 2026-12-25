"""The feedback box, through the requests the browser sends, and the link to the docs site."""

import json
from pathlib import Path
from typing import Any

from dash import Dash

from debugger.app import build_app
from debugger.composition import load_registry


def _layout(app: Dash) -> dict[str, Any]:
    return {c.id: c for c in app.layout._traverse() if getattr(c, "id", None)}  # pyright: ignore


def _submit(app: Dash, text: str | None, kind: str = "idea", panel: str = "ab") -> Any:
    (key,) = (k for k in app.callback_map if "feedback-result." in k)
    spec = app.callback_map[key]
    values = {
        "feedback-submit.n_clicks": 1,
        "feedback-text.value": text,
        "feedback-kind.value": kind,
        "feedback-panel.value": panel,
        "url.href": "http://127.0.0.1:8065/?seed=1",
        "url.search": "?seed=7&stft-clip=librosa",  # newer than the href
    }

    def with_value(dep: dict[str, str]) -> dict[str, Any]:
        return {**dep, "value": values[f"{dep['id']}.{dep['property']}"]}

    body = {
        "output": key,
        "outputs": [
            {"id": o.component_id, "property": o.component_property} for o in spec["output"]
        ],
        "inputs": [with_value(d) for d in spec["inputs"]],
        "state": [with_value(d) for d in spec["state"]],
        "changedPropIds": ["feedback-submit.n_clicks"],
    }
    response = app.server.test_client().post("/_dash-update-component", json=body)
    assert response.status_code == 200, response.data
    return response.get_json()["response"]


def test_submitting_saves_the_note_with_the_current_settings(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox.jsonl"
    response = _submit(build_app(load_registry(), inbox=inbox), "show cents")
    (note,) = [json.loads(line) for line in inbox.read_text("utf-8").splitlines()]
    assert (note["text"], note["kind"], note["panel"]) == ("show cents", "idea", "ab")
    assert note["url"] == "http://127.0.0.1:8065/?seed=7&stft-clip=librosa"
    assert len(note["commit"]) == 40
    confirmation = response["feedback-result"]["children"]
    assert note["id"] in confirmation
    assert "show cents" in confirmation
    assert response["feedback-text"]["value"] == ""


def test_an_empty_note_is_refused_and_the_box_says_so(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox.jsonl"
    response = _submit(build_app(load_registry(), inbox=inbox), "  ")
    assert "empty" in response["feedback-result"]["children"]
    assert "feedback-text" not in response  # what was typed stays
    assert not inbox.exists()


def test_a_write_that_fails_is_reported_and_keeps_the_text(tmp_path: Path) -> None:
    response = _submit(build_app(load_registry(), inbox=tmp_path), "a note")  # a directory
    assert "Not saved" in response["feedback-result"]["children"]
    assert "feedback-text" not in response


def test_the_box_offers_every_panel_and_the_page_as_a_whole() -> None:
    app = build_app(load_registry())
    options = _layout(app)["feedback-panel"].options
    assert next(o["value"] for o in options) == "general"
    assert {"clip", "ab", "waterfall", "helix"} <= {o["value"] for o in options}


def test_the_debugger_links_to_the_docs_site() -> None:
    app = build_app(load_registry(), docs_url="http://127.0.0.1:8066")
    assert _layout(app)["docs-link"].href == "http://127.0.0.1:8066"
