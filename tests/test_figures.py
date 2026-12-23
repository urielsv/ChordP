"""Figure builders: a fixed seed gives a figure with the expected traces. No image export here."""

import plotly.graph_objects as go
import pytest

from debugger.figures import FIGURES, aliasing_fold


def test_aliasing_fold_has_the_expected_traces() -> None:
    fig = aliasing_fold(seed=0)
    assert isinstance(fig, go.Figure)
    traces = [t for t in fig.data if isinstance(t, go.Scatter)]
    assert [t.name for t in traces] == [
        "tone above Nyquist",
        "samples",
        "alias",
        "apparent frequency",
        "this tone",
    ]
    assert traces[1].mode == "markers"


def test_aliasing_fold_is_deterministic_per_seed() -> None:
    assert aliasing_fold(seed=3).to_dict() == aliasing_fold(seed=3).to_dict()
    assert aliasing_fold(seed=3).to_dict() != aliasing_fold(seed=4).to_dict()


@pytest.mark.parametrize("name", list(FIGURES))
def test_every_registered_figure_builds(name: str) -> None:
    assert len(FIGURES[name].builder(0).to_dict()["data"]) > 0
