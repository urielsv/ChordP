"""Inverse STFT by weighted overlap-add, behind a stage Protocol.

Each column of the STFT goes back to `n_fft` samples with an inverse FFT, is multiplied by the
analysis window again and is added at its place. A sample covered by several frames has then
been multiplied by the window twice in each of them, so it is divided by the sum of the
squared windows over it (Griffin and Lim 1984):

    y[t] = sum_m w[t - m H] frame_m[t - m H] / sum_m w[t - m H]^2

For the STFT of a signal this gives the signal back. For a spectrogram that no signal has (a
masked one, say) it gives the signal whose STFT is closest to it in squared error.

Edges. With `center=True` the frames cover the `n_fft // 2` zeros added on each side, which
are cut off again, so the first and last samples of the clip are normalized like any other.

What cannot be inverted: a sample whose sum of squared windows is zero was not recorded, and
asking for it raises ValueError. With our periodic windows that means

- `hop > n_fft`, any window: there are gaps between frames;
- `hop == n_fft` with Hann or Blackman: `w[0] = 0`, so one sample per frame is lost
  (rectangular and Hamming never reach zero and do invert);
- `center=False` with Hann or Blackman: sample 0 is only ever under `w[0]`;
- a `length` beyond the last frame.

With `center=True` and `hop <= n_fft // 2`, every window and every length of the original
clip can be inverted. A longer hop can leave the end of the clip uncovered.

What can be inverted but should not be trusted: where the sum of squared windows is small, the
division magnifies whatever is not consistent between frames (a mask, noise). `noise_gain` says
by how much. With Hann and n_fft = 2048 it is 0.8 at hop 512, 1.4 at hop 1024, 19 at hop 1792
and 522 at hop 2000. The STFT of an untouched signal still inverts exactly; a masked one gets
loud clicks between the frames.
"""

from typing import Protocol

import numpy as np

from chordp.dsp.stft import ComplexArray, RealArray, StftConfig
from chordp.dsp.windows import get_window

# A sum of squared windows below this is a zero: Blackman's `w[0]` rounds to -1.4e-17 (square
# 2e-34), while its `w[1]`, the smallest true value, squares to 3e-15 at n_fft = 8192.
MIN_WINDOW_POWER = 1e-20


class Istft(Protocol):
    """Inverse STFT stage: `(spec, sr, config, length)` to `length` samples.

    `spec` has shape `(1 + n_fft // 2, n_frames)` and `config` is the one that made it.
    `length=None` means all that the frames span, which can be up to `hop - 1` samples short of
    the original clip.
    """

    def __call__(
        self, spec: ComplexArray, sr: int, config: StftConfig, length: int | None = None, /
    ) -> RealArray: ...


def noise_gain(config: StftConfig) -> float:
    """The worst factor by which the inverse STFT scales noise in the frames; inf at a gap.

    Noise of size 1 in every sample of every frame (before the second window) comes out of the
    weighted overlap-add with size `1 / sqrt(sum of squared windows)`. This takes the smallest
    sum away from the clip's ends, so it depends only on the config.
    """
    squared = get_window(config.window, config.n_fft) ** 2
    hop = config.hop
    # One period of the sum of squared windows, with frames without end on both sides.
    power = np.zeros(hop)
    for start in range(0, config.n_fft, hop):
        piece = squared[start : start + hop]
        power[: len(piece)] += piece
    lowest = float(power.min())
    return float("inf") if lowest <= MIN_WINDOW_POWER else 1.0 / lowest**0.5


def istft(
    spec: ComplexArray, sr: int, config: StftConfig, length: int | None = None, /
) -> RealArray:
    """Our inverse STFT. Raises ValueError if a requested sample cannot be recovered."""
    if sr <= 0:
        raise ValueError(f"sr must be positive, got {sr}")
    n_fft, hop = config.n_fft, config.hop
    if spec.ndim != 2 or spec.shape[0] != 1 + n_fft // 2 or spec.shape[1] == 0:
        raise ValueError(f"spec needs {1 + n_fft // 2} rows and a frame, got shape {spec.shape}")
    n_frames = int(spec.shape[1])
    pad = n_fft // 2 if config.center else 0
    spanned = n_fft + hop * (n_frames - 1)
    if length is None:
        length = spanned - 2 * pad
    if length < 0:
        raise ValueError(f"length must not be negative, got {length}")

    window = get_window(config.window, n_fft)
    frames = np.fft.irfft(spec, n=n_fft, axis=0).T * window
    total = max(spanned, pad + length)
    added = np.zeros(total)
    window_power = np.zeros(total)
    for m in range(n_frames):
        added[m * hop : m * hop + n_fft] += frames[m]
        window_power[m * hop : m * hop + n_fft] += window**2

    added = added[pad : pad + length]
    window_power = window_power[pad : pad + length]
    lost = np.flatnonzero(window_power <= MIN_WINDOW_POWER)
    if lost.size:
        raise ValueError(
            f"this STFT cannot be inverted: no window reaches sample {lost[0]} "
            f"({lost.size} of {length} samples), with window={config.window}, n_fft={n_fft}, "
            f"hop={hop}, center={config.center}; use a hop of at most n_fft // 2 with center=True"
        )
    return added / window_power
