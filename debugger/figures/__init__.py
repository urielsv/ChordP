"""Figure builders: a seed in, a Plotly figure out. Shared by doc figures and the debugger.

One module per stage. A module's `FIGURES` dict is picked up by discovery, so adding a stage
means adding a module here and editing no other one.
"""

from debugger.discovery import submodules
from debugger.figures.common import FigureSpec


def collect_figures() -> dict[str, FigureSpec]:
    figures: dict[str, FigureSpec] = {}
    for module in submodules(__name__):
        for name, spec in getattr(module, "FIGURES", {}).items():
            if name in figures:
                raise ValueError(f"two figures are called {name!r}")
            figures[name] = spec
    # By learning doc, the order `--list` and `all` use.
    return dict(sorted(figures.items(), key=lambda item: item[1].doc))


FIGURES = collect_figures()
