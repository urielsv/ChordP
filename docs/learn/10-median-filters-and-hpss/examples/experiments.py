"""The experiments of the side trips of chapter 10.

uv run python docs/learn/10-median-filters-and-hpss/examples/experiments.py
"""

import numpy as np
from separation import SR, energy_share, sdr_db, separate

from chordp.dsp.hpss import HpssConfig, hpss
from chordp.dsp.istft import istft
from chordp.dsp.stft import RealArray, StftConfig, stft
from debugger.figures.hpss import chord_and_clicks

PITCHES_HZ = (196.0, 1000.0, 2000.0, 4000.0)
VIBRATO_CENTS = (25, 50, 100)
BEND_SEMITONES_PER_S = (2, 4, 10, 24)


def percussive_share(f: RealArray) -> float:
    """The share of a sine of frequency `f[n]` called percussive, in its middle second."""
    y = 0.3 * np.sin(2 * np.pi * np.cumsum(f) / SR)
    _, percussive = separate(y)
    middle = slice(SR // 2, 3 * SR // 2)
    return energy_share(percussive[middle], y[middle])


def vibrato_share(pitch: float, cents: float) -> float:
    """A vibrato of +- `cents`, 6 times a second."""
    t = np.arange(2 * SR) / SR
    return percussive_share(pitch * 2 ** (cents / 1200 * np.sin(2 * np.pi * 6 * t)))


def bend_share(pitch: float, semitones_per_s: float) -> float:
    """A pitch that rises without stopping and passes `pitch` at 1 s."""
    t = np.arange(2 * SR) / SR
    return percussive_share(pitch * 2 ** (semitones_per_s * (t - 1) / 12))


def mean_filter(x: RealArray, size: int, axis: int) -> RealArray:
    """Like the median filter, with the average of the window in place of its middle value."""
    pad = [(size // 2, size // 2) if a == axis else (0, 0) for a in range(x.ndim)]
    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(x, pad, mode="symmetric"), size, axis=axis
    )
    return windows.mean(axis=-1)


def with_mask(y: RealArray, mask: RealArray) -> RealArray:
    """The clip left after multiplying the STFT of `y` by `mask`."""
    config = StftConfig()
    return istft(stft(y, SR, config) * mask, SR, config, len(y))


def median_and_mean() -> dict[str, tuple[float, float]]:
    """SDR of both parts with median filters and with mean filters in their place."""
    tones, clicks = chord_and_clicks(0)
    y, config, stft_config = tones + clicks, HpssConfig(), StftConfig()
    magnitude = np.abs(stft(y, SR, stft_config))
    h = mean_filter(magnitude, config.kernel_harmonic, axis=1)
    p = mean_filter(magnitude, config.kernel_percussive, axis=0)
    mask = h**2 / np.maximum(h**2 + p**2, 1e-300)
    harmonic, percussive = separate(y)
    return {
        "median": (sdr_db(tones, harmonic), sdr_db(clicks, percussive)),
        "mean": (sdr_db(tones, with_mask(y, mask)), sdr_db(clicks, with_mask(y, 1 - mask))),
    }


def ideal_ratio_mask() -> tuple[float, float]:
    """The same scores when the mask is made from the true parts, which only a test has."""
    tones, clicks = chord_and_clicks(0)
    config = StftConfig()
    a = np.abs(stft(tones, SR, config)) ** 2
    b = np.abs(stft(clicks, SR, config)) ** 2
    mask = a / np.maximum(a + b, 1e-300)
    y = tones + clicks
    return sdr_db(tones, with_mask(y, mask)), sdr_db(clicks, with_mask(y, 1 - mask))


def noise_shares(margin: float, seed: int = 0) -> tuple[float, float, float]:
    """Where white noise goes: the energy shares of harmonic, percussive and what is left out."""
    y = 0.2 * np.random.default_rng(seed).standard_normal(2 * SR)
    harmonic, percussive = separate(y, HpssConfig(margin=margin))
    left = y - harmonic - percussive
    return energy_share(harmonic, y), energy_share(percussive, y), energy_share(left, y)


def loudest_sample(hop: int) -> tuple[float, float]:
    """The peak of the strum's harmonic part, and of the strum, at this hop."""
    tones, clicks = chord_and_clicks(0)
    y, config = tones + clicks, StftConfig(hop_length=hop)
    parts = hpss(stft(y, SR, config), SR, HpssConfig())
    return float(np.abs(istft(parts.harmonic, SR, config, len(y))).max()), float(np.abs(y).max())


def main() -> None:
    print("Share called percussive, by pitch in Hz:", PITCHES_HZ)
    for cents in VIBRATO_CENTS:
        shares = "".join(f"{100 * vibrato_share(f, cents):7.1f}" for f in PITCHES_HZ)
        print(f"  vibrato of {cents:>3} cents    {shares}")
    for rate in BEND_SEMITONES_PER_S:
        shares = "".join(f"{100 * bend_share(f, rate):7.1f}" for f in PITCHES_HZ)
        print(f"  bend of {rate:>2} semitones/s {shares}")
    print("\nSDR harmonic / percussive")
    for name, (h, p) in median_and_mean().items():
        print(f"  {name:>6}: {h:5.1f} / {p:5.1f}")
    h, p = ideal_ratio_mask()
    print(f"   ideal: {h:5.1f} / {p:5.1f}")
    print("\nWhite noise: harmonic, percussive, left out")
    for margin in (1.0, 2.0, 3.0):
        shares = ", ".join(f"{100 * s:4.1f} %" for s in noise_shares(margin))
        print(f"  margin {margin}: {shares}")
    print("\nPeak of the harmonic part (the clip's in brackets)")
    for hop in (512, 1024, 2000):
        part, whole = loudest_sample(hop)
        print(f"  hop {hop}: {part:5.2f} ({whole:.2f})")


if __name__ == "__main__":
    main()
