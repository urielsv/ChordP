"""Figure builders: a fixed seed gives a figure with the expected traces. No image export here."""

import plotly.graph_objects as go
import pytest

from debugger.figures import FIGURES, aliasing_fold, phasor_sum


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


def test_phasor_sum_center_of_mass_leaves_the_origin_only_on_a_match() -> None:
    traces = phasor_sum(seed=0).to_dict()["data"]
    centers = [t for t in traces if t["name"] == "center of mass"]
    assert len(centers) == 3
    magnitudes = [abs(complex(t["x"][0], t["y"][0])) for t in centers]
    # Probes at 1, 3 and 5 Hz against a 3 Hz tone of amplitude 1: only the middle one matches.
    assert magnitudes[0] < 1e-9
    assert magnitudes[1] == pytest.approx(0.5)
    assert magnitudes[2] < 1e-9


def test_phasor_sum_is_deterministic_per_seed() -> None:
    assert phasor_sum(seed=3).to_dict() == phasor_sum(seed=3).to_dict()
    assert phasor_sum(seed=3).to_dict() != phasor_sum(seed=4).to_dict()


@pytest.mark.parametrize("name", list(FIGURES))
def test_every_registered_figure_builds(name: str) -> None:
    assert len(FIGURES[name].builder(0).to_dict()["data"]) > 0


def test_window_figures_have_one_trace_per_window() -> None:
    fig = FIGURES["window-shapes-and-spectra"].builder(0)
    traces = [t for t in fig.data if isinstance(t, go.Scatter)]
    assert [t.name for t in traces] == [
        n for name in ("rectangular", "hann", "hamming", "blackman") for n in (name, name)
    ]


def test_off_bin_leakage_depends_on_the_seed_only_through_the_phase() -> None:
    build = FIGURES["off-bin-leakage"].builder
    assert build(1).to_dict() == build(1).to_dict()
    assert build(1).to_dict() != build(2).to_dict()


def test_ks_pitch_error_compares_integer_and_fractional_delay() -> None:
    fig = FIGURES["ks-pitch-error"].builder(0)
    traces = [t for t in fig.data if isinstance(t, go.Scatter)]
    integer, fractional = traces[0], traces[1]
    assert integer.name == "integer delay"
    assert fractional.name == "fractional delay"
    assert integer.y is not None
    assert fractional.y is not None
    assert max(abs(v) for v in fractional.y) < 0.01 < 3.0 < max(abs(v) for v in integer.y)
