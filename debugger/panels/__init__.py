"""Debugger panels, one module per stage.

A module lists its panels in a `PANELS` tuple. Discovery collects them, so adding a stage's panel
means adding a module here and editing no other one.
"""

from debugger.discovery import submodules
from debugger.panels.common import Context, Panel, Slot, declared_flags


def collect_panels() -> tuple[Panel, ...]:
    """Every panel of every stage, in page order. Ids must be unique."""
    panels = [p for m in submodules(__name__) for p in getattr(m, "PANELS", ())]
    if len({p.id for p in panels}) != len(panels):
        raise ValueError("two panels share an id")
    return tuple(sorted(panels, key=lambda p: (p.order, p.id)))


__all__ = ["Context", "Panel", "Slot", "collect_panels", "declared_flags"]
