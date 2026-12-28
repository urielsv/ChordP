"""The phasor helix: center of mass, the point cap and the figure."""

from pathlib import Path

import numpy as np
import pytest

from chordp.synth.signals import sine
from debugger.analysis import MAX_HELIX_POINTS, MIN_POINTS_PER_TURN, helix, phasor_products
from debugger.app import build_layout
from debugger.composition import load_registry
from debugger.figures import FIGURES
from debugger.figures.dft import (
    HELIX_DEFAULT_PROBES,
    HELIX_DOC_SR,
    helix_figure,
    phasor_helix,
)
from debugger.panels import collect_panels
from debugger.panels.dft import HELIX_GRAPH_ID, render_helix
from debugger.settings import PRESETS, Settings

SR = 8000
F0 = 440.0  # one second holds an integer number of periods, and bins are 1 Hz apart


def readout(text: str) -> float:
    return float(text.rsplit("= ", 1)[1])


def clip(amplitude: float = 0.8, phase: float = 0.3) -> np.ndarray:
    return amplitude * sine(F0, sr=SR, duration=1.0, phase=phase)


def test_the_helix_cap_is_the_documented_one() -> None:
    assert MAX_HELIX_POINTS == 4_000


def test_center_of_mass_of_a_sine_is_half_the_amplitude_at_its_frequency() -> None:
    assert helix(clip(), SR, F0).magnitude == pytest.approx(0.4, abs=1e-9)


@pytest.mark.parametrize("offset", [-50.0, -5.0, 5.0, 50.0, 1000.0])
def test_center_of_mass_is_near_zero_several_bins_away(offset: float) -> None:
    assert helix(clip(), SR, F0 + offset).magnitude < 1e-9


def test_center_of_mass_is_the_dft_over_n() -> None:
    y = np.random.default_rng(0).standard_normal(SR)
    for k in (3, 440, 1234):
        assert helix(y, SR, float(k)).center == pytest.approx(np.fft.fft(y)[k] / len(y))


def test_the_center_of_mass_uses_every_sample_not_the_capped_line() -> None:
    full = helix(clip(), SR, F0, max_points=10**9)
    capped = helix(clip(), SR, F0, max_points=100)
    assert len(capped.t) <= 100
    assert capped.center == full.center


def test_the_line_is_capped_and_a_short_clip_is_left_alone() -> None:
    y = clip()
    h = helix(y, SR, F0)
    assert len(h.t) <= MAX_HELIX_POINTS < len(y)
    assert len(h.t) == len(h.re) == len(h.im)
    short = helix(y[:100], SR, F0)
    assert len(short.t) == 100
    assert np.array_equal(short.t, np.arange(100) / SR)


def test_the_line_is_the_products() -> None:
    y = clip()
    h = helix(y, SR, F0 + 7.0, max_points=len(y))
    p = phasor_products(y, SR, F0 + 7.0)
    assert np.allclose(h.re, p.real)
    assert np.allclose(h.im, p.imag)


def test_helix_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError, match="max_points"):
        helix(clip(), SR, F0, max_points=1)
    with pytest.raises(ValueError, match="empty"):
        helix(np.zeros(0), SR, F0)


def test_helix_figure_marks_the_center_of_mass_off_the_axis_only_on_a_match() -> None:
    def offset(f: float) -> float:
        data = helix_figure(clip(), SR, f).to_dict()["data"]
        (com,) = (t for t in data if t["name"] == "center of mass")
        return abs(complex(com["y"][0], com["z"][0]))

    assert offset(F0) == pytest.approx(0.4, abs=1e-9)
    assert offset(F0 + 5.0) < 1e-9


def test_the_doc_figure_is_registered_and_deterministic() -> None:
    assert FIGURES["phasor-helix"].doc == "04-dft-fft-and-phasors"
    assert phasor_helix(seed=2).to_dict() == phasor_helix(seed=2).to_dict()
    assert phasor_helix(seed=2).to_dict() != phasor_helix(seed=3).to_dict()


def test_render_helix_reads_out_the_center_of_mass() -> None:
    # The lowest note is A2 = 110 Hz: a partial there, nothing at 125.25 Hz.
    settings = Settings(positions=PRESETS["Single note (A2)"])
    _, at_partial = render_helix(settings, 110.0)
    _, between = render_helix(settings, 125.25)
    assert readout(at_partial) > 10 * readout(between)


def test_chapter_04_prints_the_readouts_of_the_default_chord() -> None:
    values = [render_helix(Settings(), f)[1].rsplit("= ", 1)[1] for f in (160.0, 165.0, 170.0)]
    chapter = Path(__file__).parent.parent / "docs/learn/04-dft-fft-and-phasors/README.md"
    quoted = "{} at 160 Hz, {} at 165 Hz and {} at 170 Hz".format(*values)
    assert quoted in chapter.read_text(encoding="utf-8")


def test_the_layout_has_the_helix_slider_and_graph() -> None:
    page = build_layout(Settings(), collect_panels(), load_registry())
    ids = {c.id for c in page._traverse() if getattr(c, "id", None)}  # pyright: ignore
    assert {"helix-freq", HELIX_GRAPH_ID, "helix-readout"} <= ids


def test_a_new_helix_figure_starts_on_the_shared_time_range() -> None:
    fig, _ = render_helix(Settings(), 110.0, [0.5, 1.0])
    assert list(fig.layout.scene.xaxis.range) == [0.5, 1.0]
    fig, _ = render_helix(Settings(), 110.0)
    assert fig.layout.scene.xaxis.range is None


@pytest.mark.parametrize("f", [50.0, 110.0, 440.0, 1000.0])
def test_the_line_keeps_enough_samples_per_turn_of_the_probe(f: float) -> None:
    sr = 22050
    y = np.random.default_rng(0).standard_normal(2 * sr)
    h = helix(y, sr, f)
    per_turn = sr / f / round((h.t[1] - h.t[0]) * sr)
    assert per_turn >= MIN_POINTS_PER_TURN
    assert len(h.t) <= MAX_HELIX_POINTS


def test_the_line_is_an_excerpt_when_the_probe_turns_fast() -> None:
    sr = 22050
    y = np.zeros(2 * sr)
    h = helix(y, sr, 1000.0)
    assert len(h.t) == MAX_HELIX_POINTS  # the first 4000 samples, 0.18 s
    assert h.t[-1] < 0.2
    assert helix(y, sr, 50.0).t[-1] > 1.9  # a slow probe still shows the whole clip


def test_the_doc_figure_has_a_smooth_curve_and_teaching_titles() -> None:
    fig = phasor_helix(seed=0)
    titles = [a.text for a in fig.layout.annotations]
    assert "160 Hz" in titles[0]
    assert "stays on the axis" in titles[0]
    assert "110 Hz (A2)" in titles[1]
    assert "leaves the axis" in titles[1]
    assert "distance from the axis: 0.500" in titles[1]
    # Chapter 04 defines X[k] for a bin, not X(f), and leaves partials to chapter 07.
    assert not any("X(f)" in t or "partial" in t for t in titles)
    assert HELIX_DOC_SR / max(HELIX_DEFAULT_PROBES) >= MIN_POINTS_PER_TURN


def test_the_title_says_when_the_line_is_an_excerpt() -> None:
    y = np.zeros(2 * 22050)
    assert "first" in helix_figure(y, 22050, 1000.0).layout.title.text
    assert "first" not in helix_figure(y, 22050, 50.0).layout.title.text
