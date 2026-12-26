"""Figure builders: a fixed seed gives a figure with the expected traces. No image export here."""

import numpy as np
import plotly.graph_objects as go
import pytest

from debugger.figures import FIGURES
from debugger.figures.dft import dft_by_hand, phasor_sum, two_phasors, wave_product
from debugger.figures.sampling import aliasing_fold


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


def test_wave_product_averages_a_half_only_for_the_same_frequency_and_phase() -> None:
    fig = wave_product(seed=0)
    products = [t for t in fig.data if isinstance(t, go.Scatter) and t.name == "product"]
    means = [float(np.mean(np.asarray(t.y))) for t in products]
    # The same wave, another frequency, and the same frequency a quarter turn late.
    np.testing.assert_allclose(means, [0.5, 0.0, 0.0], atol=1e-12)


def test_two_phasors_add_up_to_a_point_on_the_real_axis() -> None:
    fig = two_phasors(seed=0)
    ends = {
        t.name: complex(np.asarray(t.x)[-1], np.asarray(t.y)[-1])
        for t in fig.data
        if isinstance(t, go.Scatter)
    }
    assert ends["turning forwards"] + ends["turning backwards"] == pytest.approx(ends["sum"])
    assert ends["sum"].imag == pytest.approx(0.0)


def test_dft_by_hand_shows_the_center_of_each_bin() -> None:
    traces = dft_by_hand(seed=0).to_dict()["data"]
    centers = [t for t in traces if t["name"] == "center of mass"]
    values = [complex(t["x"][0], t["y"][0]) for t in centers]
    np.testing.assert_allclose(values, [1, 1 - 1j, 0, 1 + 1j], atol=1e-12)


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


def test_time_frequency_tradeoff_has_a_spectrogram_and_a_slice_per_n_fft() -> None:
    fig = FIGURES["time-frequency-tradeoff"].builder(0)
    heatmaps = [t for t in fig.data if isinstance(t, go.Heatmap)]
    slices = [t for t in fig.data if isinstance(t, go.Scatter)]
    assert len(heatmaps) == len(slices) == 3
    # Longer frames: finer frequency grid, coarser time grid.
    n_freqs = [np.asarray(h.y).size for h in heatmaps]
    n_times = [np.asarray(h.x).size for h in heatmaps]
    assert n_freqs == sorted(n_freqs)
    assert n_times == sorted(n_times, reverse=True)


def test_time_frequency_tradeoff_depends_on_the_seed_only_through_the_noise() -> None:
    build = FIGURES["time-frequency-tradeoff"].builder
    assert build(1).to_dict() == build(1).to_dict()
    assert build(1).to_dict() != build(2).to_dict()


def test_stft_framing_overlap_sums() -> None:
    fig = FIGURES["stft-framing"].builder(0)
    sums = {t["name"]: np.asarray(t.y) for t in fig.data if isinstance(t, go.Scatter) and t.name}
    # Hann frames at hop N/2 and N/4 add up to a constant (1 and 2) once fully overlapped.
    np.testing.assert_allclose(sums["hop = N/2"][256:768], 1.0)
    np.testing.assert_allclose(sums["hop = N/4"][256:768], 2.0)
