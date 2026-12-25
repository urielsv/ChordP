"""Composition root: the only place that names the implementations of the stages.

One module per stage, each with a `STAGE` entry: its implementations by name. Discovery collects
them into the registry, and the debugger builds its pickers from it. Everything else receives
implementations as arguments
([ADR 0002](../../docs/adr/0002-stages-are-protocols-injected-by-the-caller.md)).
"""

from debugger.composition.common import Registry, StageImplementations
from debugger.discovery import submodules


def load_registry() -> Registry:
    """Stage name (the module name) to its named implementations."""
    return {
        module.__name__.rsplit(".", 1)[-1]: module.STAGE
        for module in submodules(__name__)
        if hasattr(module, "STAGE")
    }


__all__ = ["Registry", "StageImplementations", "load_registry"]
