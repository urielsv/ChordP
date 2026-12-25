"""The feedback box of the debugger page. `debugger.feedback` writes the note."""

from pathlib import Path
from typing import Any

from dash import Dash, Input, Output, State, dcc, html, no_update

from debugger.feedback import KINDS, MAX_TEXT, git_commit, save_note
from debugger.panels import Panel

GENERAL = "general"  # a note about no panel in particular


def feedback_box(panels: tuple[Panel, ...]) -> html.Details:
    options = [{"label": "the whole page", "value": GENERAL}]
    options += [{"label": panel.title, "value": panel.id} for panel in panels]
    return html.Details(
        [
            html.Summary("Feedback"),
            dcc.RadioItems(list(KINDS), KINDS[0], id="feedback-kind", inline=True),
            dcc.Dropdown(options, GENERAL, id="feedback-panel", clearable=False),
            dcc.Textarea(
                id="feedback-text",
                maxLength=MAX_TEXT,
                placeholder="What is wrong, missing or unclear? The current settings go with it.",
                style={"width": "100%", "height": "90px"},
            ),
            html.Button("Save note", id="feedback-submit"),
            html.Div(id="feedback-result"),
        ]
    )


def register_feedback(app: Dash, inbox: Path) -> None:
    @app.callback(
        Output("feedback-result", "children"),
        Output("feedback-text", "value"),
        Input("feedback-submit", "n_clicks"),
        State("feedback-text", "value"),
        State("feedback-kind", "value"),
        State("feedback-panel", "value"),
        State("url", "href"),
        State("url", "search"),
        prevent_initial_call=True,
    )
    def submit(  # pyright: ignore[reportUnusedFunction]
        _clicks: int, text: str | None, kind: str, panel: str, href: str | None, search: str | None
    ) -> tuple[str, Any]:
        # The app writes `search` without reloading, so `href` may hold an older query.
        url = (href or "").split("?")[0] + (search or "")
        try:
            note = save_note(inbox, text=text, kind=kind, panel=panel, url=url, commit=git_commit())
        except (ValueError, OSError) as exc:
            return f"Not saved: {exc}", no_update
        return f"Saved {note['kind']} {note['id']} ({note['panel']}): {note['text']}", ""
