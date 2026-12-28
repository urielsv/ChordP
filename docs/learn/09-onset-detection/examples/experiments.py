"""The experiments of chapter 09: clips built for one question each, and what the detector finds.

Every clip is seeded. Strums are rendered one by one with `render_chord`, given a gain, and
placed at their times; a strum stops the previous one with a 5 ms fade, as in the bench. The
times are moved off the frame grid by a random fraction of a hop, so that the errors are not
those of a few fixed positions.

    uv run python docs/learn/09-onset-detection/examples/experiments.py           # the numbers
    uv run python docs/learn/09-onset-detection/examples/experiments.py --sounds  # WAV files
"""

import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bench.onsets import score_onsets
from chordp.dsp.onsets import (
    OnsetPickingConfig,
    OnsetStrengthConfig,
    detect_onsets,
    pick_onsets,
    spectral_flux,
)
from chordp.dsp.stft import StftConfig, stft
from chordp.synth.chord import ChordConfig, render_chord
from chordp.synth.signals import num_samples
from chordp.synth.wav import write_wav

SR = 22_050
HOP = 512
CHORDS = (
    ((1, 3), (2, 2), (3, 0), (4, 1), (5, 0)),  # C
    ((0, 3), (1, 2), (2, 0), (3, 0), (4, 0), (5, 3)),  # G
    ((1, 0), (2, 2), (3, 2), (4, 1), (5, 0)),  # Am
    ((0, 0), (1, 2), (2, 2), (3, 1), (4, 0), (5, 0)),  # E
)
FADE_S = 0.005


def detect(
    y: np.ndarray,
    stft_config: StftConfig | None = None,
    strength_config: OnsetStrengthConfig | None = None,
    picking_config: OnsetPickingConfig | None = None,
) -> np.ndarray:
    """Our detector, every stage at its default unless given."""
    return detect_onsets(
        y,
        SR,
        stft=stft,
        strength=spectral_flux,
        picking=pick_onsets,
        stft_config=stft_config,
        strength_config=strength_config,
        picking_config=picking_config,
    ).times


def strums(
    times: Sequence[float],
    *,
    seed: int,
    gains_db: Sequence[float] | None = None,
    strum_ms: float = 20.0,
    tail_s: float = 1.0,
) -> np.ndarray:
    """Chords strummed at `times` (s), each `gains_db` below full level, cycling through CHORDS."""
    gains_db = gains_db or [0.0] * len(times)
    ends = [*times[1:], times[-1] + tail_s]
    y = np.zeros(num_samples(SR, ends[-1]))
    for i, (start, end, gain) in enumerate(zip(times, ends, gains_db, strict=True)):
        chord = ChordConfig(
            CHORDS[i % len(CHORDS)],
            strum_ms=strum_ms,
            direction="down" if i % 2 == 0 else "up",
            duration=end - start,
        )
        voice, _ = render_chord(chord, sr=SR, seed=seed * 1000 + i)
        if i < len(times) - 1:
            fade = num_samples(SR, FADE_S)
            voice[-fade:] *= np.linspace(1.0, 0.0, fade)
        a = round(start * SR)
        y[a : a + len(voice)] = voice[: len(y) - a] * 10 ** (gain / 20)
    return y


def grid_times(n: int, gap_s: float, rng: np.random.Generator, first: float = 0.0) -> list[float]:
    """n strum times `gap_s` apart from `first`, each moved by a random fraction of a hop."""
    jitter = rng.uniform(0.0, HOP / SR, n)
    jitter[0] = 0.0
    return [float(first + i * gap_s + jitter[i]) for i in range(n)]


@dataclass(frozen=True)
class Result:
    recall: float
    precision: float
    mean_error_ms: float


def run(
    clips: Sequence[tuple[np.ndarray, Sequence[float]]], **configs: StftConfig | object
) -> Result:
    """Score the detector on (audio, true onsets) pairs, adding the counts first."""
    matched = missed = extra = 0
    errors: list[float] = []
    for y, truth in clips:
        score = score_onsets(truth, detect(y, **configs))  # pyright: ignore[reportArgumentType]
        matched, missed, extra = (
            matched + score.matched,
            missed + score.missed,
            extra + score.extra,
        )
        errors += score.errors_s
    mean = 1000 * float(np.mean(errors)) if errors else float("nan")
    return Result(matched / (matched + missed), matched / max(matched + extra, 1), mean)


N_CLIPS = 6  # clips of 8 strums each: 48 strums per condition
STRUMS = 8


def soft_strums(db: float, seed: int = 0) -> Result:
    """Every other strum `db` softer than the loud ones."""
    rng = np.random.default_rng(seed)
    clips = []
    for c in range(N_CLIPS):
        times = grid_times(STRUMS, 1.0, rng)
        gains = [0.0 if i % 2 == 0 else -db for i in range(STRUMS)]
        clips.append((strums(times, seed=seed + c, gains_db=gains), times))
    return run(clips)


def soft_strum_peaks(db: float, seed: int = 0) -> tuple[list[float], list[float], list[float]]:
    """The flux peak (dB) of each strum in the clips of `soft_strums`: the soft ones, the loud
    ones after the first, and the first strum of each clip, which starts from silence."""
    rng = np.random.default_rng(seed)
    soft: list[float] = []
    loud: list[float] = []
    first: list[float] = []
    for c in range(N_CLIPS):
        times = grid_times(STRUMS, 1.0, rng)
        gains = [0.0 if i % 2 == 0 else -db for i in range(STRUMS)]
        y = strums(times, seed=seed + c, gains_db=gains)
        d = detect_onsets(y, SR, stft=stft, strength=spectral_flux, picking=pick_onsets)
        t, curve = d.envelope_times[: d.usable], d.envelope[: d.usable]
        for i, start in enumerate(times):
            peak = float(curve[(t >= start - 0.03) & (t <= start + 0.08)].max())
            (first if i == 0 else loud if i % 2 == 0 else soft).append(peak)
    return soft, loud, first


def with_noise(snr_db: float, seed: int = 0, first: float = 0.0) -> Result:
    """White noise at `snr_db` below the power of the strums, over the whole clip."""
    rng = np.random.default_rng(seed)
    clips = []
    for c in range(N_CLIPS):
        times = grid_times(STRUMS, 1.0, rng, first=first)
        y = strums(times, seed=seed + c)
        power = np.mean(y[round(first * SR) :] ** 2)
        noise = rng.standard_normal(len(y)) * np.sqrt(power * 10 ** (-snr_db / 10))
        clips.append((y + noise, times))
    return run(clips)


def string_gap(gap_ms: float, seed: int = 0) -> Result:
    """Strums whose strings start `gap_ms` apart."""
    rng = np.random.default_rng(seed)
    clips = []
    for c in range(N_CLIPS):
        times = grid_times(STRUMS, 1.0, rng)
        clips.append((strums(times, seed=seed + c, strum_ms=gap_ms), times))
    return run(clips)


def strum_gap(gap_s: float, seed: int = 0, strum_ms: float = 20.0) -> Result:
    """Strums `gap_s` apart, their strings `strum_ms` apart."""
    rng = np.random.default_rng(seed)
    clips = []
    for c in range(N_CLIPS):
        times = grid_times(STRUMS, gap_s, rng)
        clips.append((strums(times, seed=seed + c, strum_ms=strum_ms), times))
    return run(clips)


def _from_silence(kind: str, n: int, seed: int) -> list[tuple[np.ndarray, int]]:
    """`n` clips of one second where a click, a tone or a strum starts from silence."""
    rng = np.random.default_rng(seed)
    clips = []
    for i in range(n):
        start = round(rng.uniform(0.3, 0.6) * SR)
        y = np.zeros(SR)
        if kind == "click":
            y[start] = 1.0
        elif kind == "tone":
            k = np.arange(SR - start)
            freq = rng.uniform(80.0, 1000.0)
            y[start:] = np.sin(2 * np.pi * freq * k / SR) * np.exp(-3.0 * k / SR)
        else:
            y[start:] = strums([0.0], seed=seed * 1000 + i, tail_s=(SR - start) / SR)[: SR - start]
        clips.append((y, start))
    return clips


def timing(kind: str, n: int = 200, seed: int = 0, config: StftConfig | None = None) -> float:
    """Mean error, in hops, of a sound that starts from silence at a random time."""
    config = config or StftConfig()
    errors = [
        (detect(y, config)[0] - start / SR) * SR / config.hop
        for y, start in _from_silence(kind, n, seed)
    ]
    return float(np.mean(errors))


def first_frame_share(kind: str, n: int = 200, seed: int = 0) -> float:
    """How often the picker takes the first frame that holds the start of the sound (defaults)."""
    taken = 0
    for y, start in _from_silence(kind, n, seed):
        frame = int(
            detect_onsets(y, SR, stft=stft, strength=spectral_flux, picking=pick_onsets).frames[0]
        )
        first = next(m for m in range(len(y)) if m * HOP + 1024 > start)  # n_fft / 2 = 1024
        taken += frame == first
    return taken / n


def near_the_end(distance_ms: float, n: int = 20, seed: int = 0) -> float:
    """The fraction of strums found when they start `distance_ms` before the clip ends."""
    found = 0
    for i in range(n):
        times = [0.0, 1.0 + i * 0.001]
        y = strums(times, seed=seed + i, tail_s=distance_ms / 1000)
        hits = score_onsets(times, detect(y)).matched
        found += hits == 2
    return found / n


def tempo_bpm(y: np.ndarray, config: StftConfig | None = None) -> float:
    """The tempo whose beat period gives the largest autocorrelation of the onset strength."""
    config = config or StftConfig(n_fft=2048, hop_length=256)
    envelope = spectral_flux(np.abs(stft(y, SR, config)), OnsetStrengthConfig())
    e = envelope - envelope.mean()
    lags = np.arange(1, len(e) // 2)
    corr = np.array([np.dot(e[:-lag], e[lag:]) for lag in lags])
    frame_rate = SR / config.hop
    # Between 40 and 240 beats per minute.
    allowed = (lags >= frame_rate * 60 / 240) & (lags <= frame_rate * 60 / 40)
    best = lags[allowed][np.argmax(corr[allowed])]
    return 60 * frame_rate / best


SOUNDS = Path(__file__).resolve().parents[4] / "data" / "sounds" / "09-onset-detection"
E_MAJOR = CHORDS[3]


def two_clicks(gap_ms: float) -> np.ndarray:
    """Two clicks `gap_ms` apart, three times, one second apart."""
    y = np.zeros(3 * SR)
    for start in (0.2, 1.2, 2.2):
        a = round(start * SR)
        y[a] = y[a + round(gap_ms * SR / 1000)] = 0.9
    return y


def one_strum(gap_ms: float, direction: str) -> np.ndarray:
    """An E major strum whose strings start `gap_ms` apart, down (low E first) or up."""
    chord = ChordConfig(E_MAJOR, strum_ms=gap_ms, direction=direction, duration=1.5)  # pyright: ignore[reportArgumentType]
    y, _ = render_chord(chord, sr=SR, seed=0)
    return y


def write_sounds(folder: Path = SOUNDS) -> list[Path]:
    """The sounds of chapter 09 as WAV files in `folder` (gitignored: data/ is not committed)."""
    folder.mkdir(parents=True, exist_ok=True)
    sounds = {f"clicks-{g}ms": two_clicks(g) for g in (0.5, 2, 5, 20)}
    for gap in (5, 15, 30, 60):
        for direction in ("down", "up"):
            sounds[f"strum-{gap}ms-{direction}"] = one_strum(gap, direction)
    paths = []
    for name, y in sounds.items():
        write_wav(folder / f"{name}.wav", y, sr=SR)
        paths.append(folder / f"{name}.wav")
    return paths


if __name__ == "__main__":
    if "--sounds" in sys.argv:
        for path in write_sounds():
            print(path)
        sys.exit()
    for db in (20, 30, 40):
        print(f"every other strum {db} dB softer:", soft_strums(db))
    for snr in (30, 20, 10):
        print(f"noise at {snr} dB SNR:", with_noise(snr))
    print("noise at 40 dB SNR, first strum at 0.5 s:", with_noise(40, first=0.5))
    for gap in (40, 50, 60):
        print(f"strings {gap} ms apart:", string_gap(gap))
    for gap in (0.2, 0.15):
        print(f"strums {gap * 1000:.0f} ms apart:", strum_gap(gap))
    print("strums 150 ms apart, strings 10 ms apart:", strum_gap(0.15, strum_ms=10.0))
    for kind in ("click", "tone", "strum"):
        print(f"mean error from silence, {kind}: {timing(kind):+.2f} hops")
    for d in (10, 20, 30, 50):
        print(f"strum {d} ms before the end: found {near_the_end(d):.0%}")
