"""The figures of chapters 01 and 02 show what their text says. No image export here."""

import numpy as np
import numpy.typing as npt
import plotly.graph_objects as go
import pytest

from debugger.figures.phasors import (
    adding_phasors,
    average_of_a_turn,
    beats,
    multiply_is_turn,
    rotation_to_waves,
    taylor_path,
    two_phasors,
)
from debugger.figures.sound import (
    guitar_frequencies,
    missing_fundamental,
    pressure_wave,
    string_modes,
    why_twelve,
)


def curves(fig: go.Figure, name: str) -> list[tuple[npt.NDArray[np.float64], ...]]:
    return [
        (np.asarray(t.x, dtype=float), np.asarray(t.y, dtype=float))
        for t in fig.data
        if isinstance(t, go.Scatter) and t.name == name
    ]


def end(fig: go.Figure, name: str) -> complex:
    x, y = curves(fig, name)[0]
    return complex(x[-1], y[-1])


def test_the_pressure_peaks_where_the_air_has_not_moved() -> None:
    fig = pressure_wave(seed=0)
    pressure = curves(fig, "pressure change")[0][1]
    displacement = curves(fig, "how far the air has moved")[0][1]
    assert abs(displacement[np.argmax(pressure)]) < 0.01
    # The change along x of the displacement is what squeezes the air.
    slope = np.gradient(displacement)
    assert np.corrcoef(slope, pressure)[0, 1] == pytest.approx(-1.0, abs=1e-3)


def test_the_frets_are_evenly_spaced_only_on_the_logarithmic_axis() -> None:
    traces = [t for t in guitar_frequencies(0).data if isinstance(t, go.Scatter)]
    frets = {t.name: np.asarray(t.x, dtype=float) for t in traces}
    low, high = frets["low E string"], frets["high E string"]
    assert np.ptp(high) == pytest.approx(4 * np.ptp(low))
    np.testing.assert_allclose(np.diff(np.log2(low)), 1 / 12)


def test_string_modes_stay_still_at_their_nodes() -> None:
    shapes = curves(string_modes(0), "one extreme")
    assert len(shapes) == 4
    for n, (x, y) in enumerate(shapes, start=1):
        np.testing.assert_allclose(np.interp(np.arange(n + 1) / n, x, y), 0, atol=1e-3)


def test_twelve_is_the_first_division_with_an_error_of_two_cents() -> None:
    n, error = (np.concatenate(a) for a in zip(*curves(why_twelve(0), "error"), strict=True))
    small = [int(k) for k, e in sorted(zip(n, error, strict=True)) if e < 2]
    assert small[:3] == [12, 24, 29]


def test_the_wave_without_its_fundamental_repeats_with_the_same_period() -> None:
    fig = missing_fundamental(0)
    for name in ("partials 1 to 8", "partials 2 to 8"):
        t, y = curves(fig, name)[0]
        period = 1000 / 82.41  # ms
        for shift, same in ((period, True), (period / 2, False)):
            later = np.interp(t[: t.size // 3] + shift, t, y)
            assert np.allclose(later, y[: t.size // 3], atol=0.02) == same


def test_rotation_shows_the_coordinates_of_the_point() -> None:
    fig = rotation_to_waves(0)
    point = end(fig, "the point")
    assert abs(point) == pytest.approx(1)
    assert end(fig, "cosine now").imag == pytest.approx(point.real)
    assert end(fig, "sine now").imag == pytest.approx(point.imag)


def test_multiplying_turns_and_stretches() -> None:
    fig = multiply_is_turn(0)
    z, w, product = (end(fig, n) for n in ("z", "w", "w times z"))
    assert product == pytest.approx(w * z)


def test_the_taylor_terms_walk_to_the_point_on_the_circle() -> None:
    assert end(taylor_path(0), "terms of the series") == pytest.approx(np.exp(2j), abs=1e-3)


def test_two_phasors_add_up_to_a_point_on_the_real_axis() -> None:
    fig = two_phasors(0)
    total = end(fig, "turning forwards") + end(fig, "turning backwards")
    assert total == pytest.approx(end(fig, "sum"))
    assert end(fig, "sum").imag == pytest.approx(0.0)


def test_adding_phasors_gives_the_sum_of_the_waves() -> None:
    fig = adding_phasors(0)
    assert end(fig, "sum") == pytest.approx(3 - 4j)
    waves = [curves(fig, n)[0][1] for n in ("3 cos θ", "4 cos(θ - 90°)", "the sum")]
    np.testing.assert_allclose(waves[0] + waves[1], waves[2], atol=1e-12)
    assert np.max(waves[2]) == pytest.approx(5, abs=1e-3)


def test_the_average_is_zero_unless_the_turn_is_cut_or_every_step_is_a_full_turn() -> None:
    fig = average_of_a_turn(0)
    centers = [complex(x[0], y[0]) for x, y in curves(fig, "average")]
    assert [abs(c) for c in centers] == pytest.approx([0, 2 / np.pi, 1], abs=2e-3)


def test_the_envelope_of_the_beats_contains_the_wave() -> None:
    fig = beats(0)
    wave, envelope = curves(fig, "sum")[0][1], curves(fig, "length of the sum")[0][1]
    assert np.all(np.abs(wave) <= envelope + 1e-9)
    assert np.min(envelope) == pytest.approx(0, abs=0.02)
