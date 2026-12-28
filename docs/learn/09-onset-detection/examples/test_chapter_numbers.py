"""The numbers printed in chapter 09: the examples by hand, the measurements and the exercises."""

import numpy as np
import pytest
from experiments import (
    E_MAJOR,
    SR,
    detect,
    first_frame_share,
    near_the_end,
    soft_strum_peaks,
    soft_strums,
    string_gap,
    strum_gap,
    strums,
    tempo_bpm,
    timing,
    with_noise,
)

from bench.clips import bench_clips
from bench.detectors import spectral_flux_onsets
from bench.onsets import OnsetScore, evaluate_onsets, score_onsets
from chordp.dsp.onsets import (
    OnsetPickingConfig,
    OnsetStrengthConfig,
    adaptive_threshold,
    detect_onsets,
    flux_times,
    log_magnitude,
    normalize,
    pick_onsets,
    spectral_flux,
)
from chordp.dsp.stft import StftConfig, stft
from chordp.synth.chord import ChordConfig, render_chord
from chordp.synth.progression import render_progression

C_MAJOR = ((1, 3), (2, 2), (3, 0), (4, 1), (5, 0))


def _detection(y: np.ndarray, config: StftConfig | None = None, **picking: float):
    return detect_onsets(
        y,
        SR,
        stft=stft,
        strength=spectral_flux,
        picking=pick_onsets,
        stft_config=config,
        picking_config=OnsetPickingConfig(**picking),
    )


# --- An example by hand ---


def test_decibels() -> None:
    assert 20 * np.log10(0.5) == pytest.approx(-6.02, abs=0.005)


def test_the_flux_of_three_bins() -> None:
    magnitude = np.array([[0, 1, 0.5, 0.5], [0, 0, 0, 0.1], [0.001] * 4])
    db, floor = log_magnitude(magnitude, 80.0)
    assert floor == -80.0
    np.testing.assert_allclose(db[:, 2], [-6.02, -80, -60], atol=0.005)
    flux = spectral_flux(magnitude, OnsetStrengthConfig())
    np.testing.assert_allclose(flux, [20 / 3, 80 / 3, 0, 20])


SMALL = OnsetPickingConfig(
    pre_max_s=0.1, post_max_s=0.1, pre_avg_s=0.2, post_avg_s=0.2, delta=0.1, wait_s=0.1
)
CURVE = np.array([0.0, 1.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.5, 0.0])


def test_picking_by_hand() -> None:
    threshold = adaptive_threshold(normalize(CURVE), SMALL.windows(10.0), SMALL.delta)
    np.testing.assert_allclose(threshold[[1, 4, 7]], [1 / 12 + 0.1, 0.3, 1 / 24 + 0.1])
    assert list(pick_onsets(CURVE, 10.0, SMALL)) == [1, 4, 7]
    higher = OnsetPickingConfig(**{**SMALL.__dict__, "delta": 0.15})
    assert list(pick_onsets(CURVE, 10.0, higher)) == [1, 4]


def test_the_time_of_frame_42() -> None:
    config = StftConfig()
    first = next(m for m in range(100) if 512 * m + 1024 > SR)
    assert first == 42
    assert pytest.approx(0.975, abs=5e-4) == 42 * 512 / SR  # its center, 24.8 ms early
    assert flux_times(43, SR, config, lag=1)[42] == pytest.approx(22_016 / SR)
    assert pytest.approx(-1.5, abs=0.05) == 1000 * (22_016 / SR - 1)
    assert pytest.approx(21.7, abs=0.05) == 1000 * (22_528 / SR - 1)


# --- The math ---


def _soft_peaks(db: float) -> tuple[list[float], np.ndarray, np.ndarray]:
    times = [0.0, 1.0, 2.0, 3.0]
    y = strums(times, seed=1, gains_db=[0, -db, 0, -db])
    d = _detection(y)
    t = d.envelope_times[: d.usable]
    curve = d.envelope[: d.usable]
    peaks = [float(curve[(t >= s - 0.03) & (t <= s + 0.08)].max()) for s in times]
    scaled = normalize(curve)
    threshold = adaptive_threshold(scaled, OnsetPickingConfig().windows(SR / 512), 0.07)
    i = int(np.flatnonzero((t >= 0.97) & (t <= 1.08))[np.argmax(scaled[(t >= 0.97) & (t <= 1.08)])])
    return peaks, scaled[[i]], threshold[[i]]


@pytest.mark.parametrize(("db", "soft"), [(0, 19.2), (10, 10.1), (20, 6.6), (30, 2.9), (40, 1.0)])
def test_a_soft_strum_rises_less(db: float, soft: float) -> None:
    peaks, _, _ = _soft_peaks(db)
    assert peaks[0] == pytest.approx(30.7, abs=0.05)
    assert peaks[1] == pytest.approx(soft, abs=0.05)


def test_a_strum_30_db_softer_is_under_the_threshold() -> None:
    _, scaled, threshold = _soft_peaks(30)
    assert scaled[0] == pytest.approx(0.094, abs=0.003)
    assert threshold[0] == pytest.approx(0.108, abs=0.001)
    _, scaled, threshold = _soft_peaks(40)
    assert scaled[0] == pytest.approx(0.033, abs=0.001)
    assert threshold[0] - 0.07 == pytest.approx(0.016, abs=0.001)


def test_the_default_windows_in_frames() -> None:
    w = OnsetPickingConfig().windows(SR / 512)
    assert pytest.approx(43.07, abs=0.005) == SR / 512
    assert (w.pre_max, w.post_max, w.pre_avg, w.post_avg, w.wait) == (1, 0, 4, 4, 1)


@pytest.mark.parametrize(
    ("kind", "mean", "first"),
    [("click", -0.47, 0.98), ("tone", -0.24, 0.76), ("strum", -0.15, 0.665)],
)
def test_the_mean_error_from_silence(kind: str, mean: float, first: float) -> None:
    assert timing(kind) == pytest.approx(mean, abs=0.005)
    assert first_frame_share(kind) == pytest.approx(first)


SOFT_TABLE = {
    0: (17.5, 13.2, 24.0, 30.8),
    10: (11.4, 9.5, 15.2, 31.5),
    20: (6.9, 4.8, 9.1, 31.5),
    30: (2.8, 2.0, 3.9, 31.5),
    40: (1.1, 0.8, 1.4, 31.5),
}


@pytest.mark.parametrize("db", SOFT_TABLE)
def test_the_soft_strum_table(db: int) -> None:
    soft, _, first = soft_strum_peaks(db)
    assert len(soft) == 24
    got = (np.median(soft), min(soft), max(soft), np.median(first))
    np.testing.assert_allclose(got, SOFT_TABLE[db], atol=0.05)


def test_the_picked_frame_is_the_first_of_the_rise() -> None:
    from debugger.figures.onsets import flux_frame_time

    titles = [a["text"] for a in flux_frame_time(0).to_dict()["layout"]["annotations"]]
    assert [t.split("picked ")[1].split(" ms")[0] for t in titles] == ["-39", "-15", "+8"]


def test_one_string_rises_lower_and_wider_with_longer_frames() -> None:
    from debugger.figures.onsets import one_string_rise, string_rise_clip

    y = string_rise_clip(0)
    peaks, widths = [], []
    for n_fft in (512, 2048, 4096):
        flux, times = one_string_rise(y, n_fft)
        near = flux[(times > 0.35) & (times < 0.75)]
        peaks.append(near.max())
        widths.append(int(np.sum(near > 0.25 * near.max())))
    np.testing.assert_allclose(peaks, [40.1, 12.5, 7.9], atol=0.05)
    assert widths == [1, 3, 5]


@pytest.mark.parametrize(("ms", "found"), [(10, 0.25), (20, 0.75), (30, 1.0)])
def test_a_strum_near_the_end_of_the_clip(ms: float, found: float) -> None:
    assert near_the_end(ms) == found


def test_the_peaks_of_close_strings_shrink() -> None:
    y, notes = render_chord(ChordConfig(E_MAJOR, strum_ms=60.0, duration=1.0), sr=SR, seed=0)
    means = []
    for n_fft in (512, 1024, 2048, 4096):
        d = _detection(y, StftConfig(n_fft=n_fft, hop_length=256))
        scaled, t = normalize(d.envelope[: d.usable]), d.envelope_times[: d.usable]
        later = [n.onset_s for n in notes][1:]
        means.append(np.mean([scaled[(t >= s - 0.01) & (t < s + 0.05)].max() for s in later]))
    np.testing.assert_allclose(means, [0.24, 0.28, 0.14, 0.04], atol=0.005)


MERGING = {
    512: [1, 1, 3, 3, 5, 6, 6, 6],
    1024: [1, 1, 2, 3, 6, 6, 6, 6],
    2048: [1, 1, 1, 1, 1, 4, 6, 6],
    4096: [1, 1, 1, 1, 1, 1, 1, 1],
}


@pytest.mark.parametrize("n_fft", MERGING)
def test_the_merging_table(n_fft: int) -> None:
    counts = []
    for gap in (10, 20, 30, 40, 50, 60, 80, 100):
        y, _ = render_chord(ChordConfig(E_MAJOR, strum_ms=gap), sr=SR, seed=0)
        counts.append(len(detect(y, StftConfig(n_fft=n_fft, hop_length=256))))
    assert counts == MERGING[n_fft]


# --- Try it ---


def test_the_debugger_examples() -> None:
    y, _ = render_chord(ChordConfig(C_MAJOR), sr=SR, seed=0)
    assert list(detect(y)) == [0.0]
    assert len(_detection(y, delta=0.72).times) == 1
    assert len(_detection(y, delta=0.73).times) == 0
    d = _detection(y)
    w = OnsetPickingConfig().windows(SR / 512)
    assert adaptive_threshold(normalize(d.envelope[: d.usable]), w, 0.0)[0] == pytest.approx(
        0.27, abs=0.005
    )
    slow, _ = render_chord(ChordConfig(C_MAJOR, strum_ms=60.0), sr=SR, seed=0)
    assert len(detect(slow, StftConfig(n_fft=512, hop_length=256))) == 5
    assert len(detect(slow, StftConfig(n_fft=4096, hop_length=256))) == 1


# --- Side trips ---


@pytest.mark.parametrize(("gap", "bpm"), [(0.5, 120.2), (0.4, 152.0), (0.75, 79.5)])
def test_the_tempo_from_the_autocorrelation(gap: float, bpm: float) -> None:
    y = strums([i * gap for i in range(12)], seed=0)
    assert tempo_bpm(y) == pytest.approx(bpm, abs=0.05)


def test_accented_eighth_notes_give_the_beat() -> None:
    gains = [0.0 if i % 2 == 0 else -12.0 for i in range(16)]
    y = strums([i * 0.25 for i in range(16)], seed=0, gains_db=gains, strum_ms=10.0)
    assert tempo_bpm(y) == pytest.approx(120.2, abs=0.05)


def test_the_flux_of_white_noise() -> None:
    assert 10 * np.log10(2) == pytest.approx(3.01, abs=0.005)
    x = np.random.default_rng(0).standard_normal(SR * 5)
    for hop, expected in ((2048, 3.03), (512, 2.44)):
        magnitude = np.abs(stft(x, SR, StftConfig(n_fft=2048, hop_length=hop)))
        flux = spectral_flux(magnitude, OnsetStrengthConfig())
        assert flux[5:-5].mean() == pytest.approx(expected, abs=0.005)


# --- Exercises ---


def test_exercise_1() -> None:
    magnitude = np.array([[0.0, 10, 10], [0.01, 0.01, 1]])
    flux = spectral_flux(magnitude, OnsetStrengthConfig(range_db=60))
    np.testing.assert_allclose(flux, [0, 30, 20])


def test_exercise_3() -> None:
    config = StftConfig(n_fft=1024, hop_length=256)
    first = next(m for m in range(100) if 256 * m + 512 > SR // 2)
    assert first == 42
    ours = flux_times(43, SR, config, lag=1)[42]
    center, last = 42 * 256 / SR, (42 * 256 + 512) / SR
    np.testing.assert_allclose(
        1000 * (np.array([center, ours, last]) - 0.5), [-12.4, -0.8, 10.8], atol=0.05
    )


def test_exercise_4() -> None:
    curve = np.array([0, 2, 1.8, 0, 0, 2, 0, 0.4, 0])
    assert list(pick_onsets(curve, 10.0, SMALL)) == [1, 5]
    eager = OnsetPickingConfig(**{**SMALL.__dict__, "pre_max_s": 0, "post_max_s": 0, "wait_s": 0})
    assert list(pick_onsets(curve, 10.0, eager)) == [1, 2, 5]


@pytest.mark.parametrize(
    ("hop", "wait", "gap_ms"), [(512, 1, 46.4), (256, 3, 46.4), (128, 5, 34.8)]
)
def test_exercise_5(hop: int, wait: int, gap_ms: float) -> None:
    assert OnsetPickingConfig().windows(SR / hop).wait == wait
    assert 1000 * (wait + 1) * hop / SR == pytest.approx(gap_ms, abs=0.05)


def test_exercise_6() -> None:
    magnitude = np.array([[1.0, 1.0], [2e-4, 6e-4], [2e-4, 5e-3]])
    for range_db, rises in ((80.0, [0, 9.54, 27.96]), (60.0, [0, 0, 13.98])):
        db, _ = log_magnitude(magnitude, range_db)
        np.testing.assert_allclose(np.maximum(np.diff(db, axis=1), 0).ravel(), rises, atol=0.005)


def test_exercise_7() -> None:
    found = detect(strums([0.4 * i for i in range(12)], seed=3))
    gaps = np.diff(found)
    assert len(found) == 12
    assert 60 / np.median(gaps) == pytest.approx(152.0, abs=0.05)
    np.testing.assert_allclose(np.unique(np.round(gaps, 3)), [0.395, 0.418])
    one_missed = np.diff(np.delete(found, 5))
    assert 60 / one_missed.mean() == pytest.approx(136.7, abs=0.05)
    assert 60 / np.median(one_missed) == pytest.approx(152.0, abs=0.05)


# --- In this project ---


def test_the_bench_score() -> None:
    results = evaluate_onsets(spectral_flux_onsets, bench_clips(0))
    total = sum((r.score for r in results), OnsetScore())
    assert (total.matched, total.missed, total.extra) == (72, 0, 0)
    assert 1000 * total.mean_error_s == pytest.approx(-4.9, abs=0.05)
    assert 1000 * total.median_error_s == pytest.approx(-4.6, abs=0.05)
    assert 1000 * total.max_abs_error_s == pytest.approx(10.8, abs=0.05)


@pytest.mark.parametrize(
    ("condition", "recall", "precision"),
    [
        (lambda: soft_strums(20), 1.0, 1.0),
        (lambda: soft_strums(30), 0.56, 1.0),
        (lambda: soft_strums(40), 0.50, 1.0),
        (lambda: with_noise(30), 1.0, 1.0),
        (lambda: with_noise(20), 0.35, 1.0),
        (lambda: with_noise(10), 0.13, 1.0),
        (lambda: with_noise(40, first=0.5), 1.0, 0.89),
        (lambda: string_gap(40), 1.0, 1.0),
        (lambda: string_gap(50), 1.0, 0.64),
        (lambda: string_gap(60), 1.0, 0.28),
        (lambda: strum_gap(0.2), 1.0, 1.0),
        (lambda: strum_gap(0.15), 0.50, 1.0),
        (lambda: strum_gap(0.15, strum_ms=10.0), 1.0, 1.0),
    ],
)
def test_where_it_breaks(condition, recall: float, precision: float) -> None:
    result = condition()  # the chapter rounds to whole percents
    assert result.recall == pytest.approx(recall, abs=0.0051)
    assert result.precision == pytest.approx(precision, abs=0.0051)


def test_tones_from_silence_are_found_within_a_hop() -> None:
    rng = np.random.default_rng(7)
    extremes = {}
    for n_fft in (512, 1024, 2048, 4096):
        config, errors = StftConfig(n_fft=n_fft), []
        for _ in range(300):
            onset, freq = rng.uniform(0.2, 0.8), rng.uniform(80, 2000)
            n = np.arange(round(1.5 * SR))
            start = round(onset * SR)
            y = np.zeros(len(n))
            k = n[start:] - start
            y[start:] = np.exp(-3.0 * k / SR) * np.sin(2 * np.pi * freq * k / SR)
            errors.append((detect(y, config)[0] - start / SR) * SR / config.hop)
        extremes[n_fft] = (min(errors), max(errors))
    assert min(lo for lo, _ in extremes.values()) == pytest.approx(-0.84, abs=0.005)
    assert max(hi for _, hi in extremes.values()) == pytest.approx(0.41, abs=0.005)


BENCH_SETTINGS = [
    (StftConfig(n_fft=512), 1, 13, -1.7),
    (StftConfig(n_fft=1024), 1, 0, -3.6),
    (StftConfig(n_fft=4096), 1, 0, -6.2),
    (StftConfig(n_fft=4096, hop_length=256), 1, 0, 5.4),
    (StftConfig(), 2, 0, -3.9),
    (StftConfig(), 3, 42, -3.3),
    (StftConfig(), 4, 47, -1.3),
]


def test_the_bench_at_other_settings() -> None:
    rendered = []
    for clip in bench_clips(0):
        y, truth = render_progression(clip.config, sr=SR, seed=clip.seed)
        rendered.append((y, [s.onset_s for s in truth]))
    for config, lag, extra, mean_ms in BENCH_SETTINGS:
        total = OnsetScore()
        for y, truth in rendered:
            found = detect(y, config, OnsetStrengthConfig(lag=lag))
            total += score_onsets(truth, found)
        assert (total.missed, total.extra) == (0, extra)
        assert 1000 * total.mean_error_s == pytest.approx(mean_ms, abs=0.05)


def test_the_power_of_a_noise_bin_is_spread_exponentially() -> None:
    from chordp.dsp.windows import get_window

    x = np.random.default_rng(0).standard_normal((2000, 2048)) * get_window("hann", 2048)
    power = np.abs(np.fft.rfft(x, axis=1)[:, 100]) ** 2
    assert np.mean(power > power.mean()) == pytest.approx(0.3705)
    assert np.mean(power > 2 * power.mean()) == pytest.approx(0.137, abs=0.0005)


def test_rectification_hardly_changes_the_strum_peaks_on_clean_clips() -> None:
    y = strums([0.0, 1.0, 2.0, 3.0], seed=1)
    db, _ = log_magnitude(np.abs(stft(y, SR, StftConfig())), 80.0)
    raw = np.diff(db, axis=1).mean(axis=0)
    rectified = np.maximum(np.diff(db, axis=1), 0).mean(axis=0)
    times = flux_times(db.shape[1], SR, StftConfig(), lag=1)[1:]
    near = (times >= 0.97) & (times <= 1.08)
    assert rectified[near].max() == pytest.approx(19.2, abs=0.05)
    assert raw[near].max() == pytest.approx(19.2, abs=0.05)


def test_exercise_4c() -> None:
    frame_rate = SR / 512
    smallest, with_ringing = 0.07 * 270 / 8, 0.108 * 30
    assert smallest == pytest.approx(2.36, abs=0.005)
    assert with_ringing == pytest.approx(3.24, abs=0.005)
    for p, found in ((2.3, [10]), (2.4, [10, 60])):
        curve = np.zeros(100)
        curve[10], curve[60] = 30.0, p
        assert list(pick_onsets(curve, frame_rate, OnsetPickingConfig())) == found


@pytest.mark.parametrize(
    ("kind", "taken", "moved"),
    [("click", 0.48, 0.99), ("tone", 0.35, 0.86), ("strum", 0.32, 0.82)],
)
def test_where_in_its_block_a_taken_start_sits(kind: str, taken: float, moved: float) -> None:
    from experiments import HOP, _from_silence  # pyright: ignore[reportPrivateUsage]

    positions: dict[bool, list[float]] = {True: [], False: []}
    for y, start in _from_silence(kind, 200, 0):
        frame = int(_detection(y).frames[0])
        first = next(m for m in range(len(y)) if m * HOP + 1024 > start)
        positions[frame == first].append((start - ((first - 1) * HOP + 1024)) / HOP)
    assert np.mean(positions[True]) == pytest.approx(taken, abs=0.005)
    assert np.mean(positions[False]) == pytest.approx(moved, abs=0.005)


def test_the_string_rise_spreads_over_about_four_and_seven_frames() -> None:
    from debugger.figures.onsets import one_string_rise, string_rise_clip

    y = string_rise_clip(0)
    counts = []
    for n_fft in (2048, 4096):
        flux, times = one_string_rise(y, n_fft)
        counts.append(int(np.sum(flux[(times > 0.35) & (times < 0.75)] > 0.5)))
    assert counts == [4, 7]
