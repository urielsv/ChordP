"""Measure how far our STFT is from librosa's, and where the difference comes from.

    uv run python docs/learn/04-time-frequency-uncertainty/examples/ab_difference.py

The difference is reported as max |ours - librosa| / max |librosa| over the whole array.
"""

import numpy as np
import numpy.typing as npt
import scipy.fft
import scipy.signal

from chordp.dsp.stft import StftConfig, stft
from chordp.dsp.windows import WINDOW_NAMES, WindowName, get_window
from chordp.synth.signals import sum_of_sines
from reference.librosa_stft import librosa_stft

SR = 22_050
N_FFTS = (256, 512, 1024, 2048, 4096)
SCIPY_WINDOW: dict[WindowName, str] = {
    "rectangular": "boxcar",
    "hann": "hann",
    "hamming": "hamming",
    "blackman": "blackman",
}


def clip(seed: int = 0) -> npt.NDArray[np.float64]:
    """Two seconds: a four-note chord of sines plus noise at a tenth of the amplitude."""
    y = sum_of_sines([110.0, 220.0, 329.63, 440.0], [1.0, 0.5, 0.4, 0.3], sr=SR, duration=2.0)
    return y + 0.1 * np.random.default_rng(seed).standard_normal(len(y))


def relative_difference(a: npt.NDArray[np.complex128], b: npt.NDArray[np.complex128]) -> float:
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def stft_difference(config: StftConfig, seed: int = 0) -> float:
    """Ours against librosa, end to end."""
    y = clip(seed)
    return relative_difference(stft(y, SR, config), librosa_stft(y, SR, config))


def window_difference(name: WindowName, n: int = 2048) -> float:
    """Our window against scipy's (which librosa uses), largest absolute difference."""
    ours = get_window(name, n)
    return float(np.max(np.abs(ours - scipy.signal.get_window(SCIPY_WINDOW[name], n))))


def fft_difference(config: StftConfig, seed: int = 0) -> float:
    """`numpy.fft.rfft` against `scipy.fft.rfft` on the very same windowed frames."""
    x = np.pad(clip(seed), config.n_fft // 2)
    frames = np.lib.stride_tricks.sliding_window_view(x, config.n_fft)[:: config.hop]
    windowed = frames * get_window(config.window, config.n_fft)
    return relative_difference(
        np.fft.rfft(windowed, axis=1), np.asarray(scipy.fft.rfft(windowed, axis=1))
    )


def main() -> None:
    print(f"{'n_fft':>6} " + " ".join(f"{name:>12}" for name in WINDOW_NAMES))
    for n_fft in N_FFTS:
        row = [stft_difference(StftConfig(n_fft=n_fft, window=name)) for name in WINDOW_NAMES]
        print(f"{n_fft:>6} " + " ".join(f"{d:>12.2e}" for d in row))
    default = StftConfig()
    print(f"\nwindow, largest absolute difference (n = {default.n_fft}):")
    for name in WINDOW_NAMES:
        print(f"  {name:<12} {window_difference(name):.2e}")
    print(f"\nnumpy.fft against scipy.fft, same frames: {fft_difference(default):.2e}")
    print(f"machine epsilon:                          {np.finfo(np.float64).eps:.2e}")


if __name__ == "__main__":
    main()
