"""Short-time Fourier transform, behind a stage Protocol.

The STFT cuts a signal into overlapping frames, multiplies each by a window and takes
the FFT of each one:

    X[k, m] = sum_{n=0}^{N-1} w[n] y[m H + n - pad] e^{-i 2 pi k n / N}

`N` is `n_fft`, `H` is the hop and `pad` is `N // 2` when `center=True`, else 0. The
conventions (periodic window, zero padding, no normalization) match librosa 1.1, so an
A/B test measures the arithmetic and not the framing.

`Stft` is the contract. The core never picks an implementation: callers (tests, the
debugger) pass one in. `stft` below is ours; the librosa adapter in `reference/` is the
oracle.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

from chordp.dsp.windows import WINDOW_NAMES, WindowName, get_window

ComplexArray = npt.NDArray[np.complex128]
RealArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class StftConfig:
    """Everything an STFT implementation needs besides the signal and its sample rate.

    `hop_length=None` means `n_fft // 4` (75 % overlap); read the resolved value from `hop`.
    """

    n_fft: int = 2048
    hop_length: int | None = None
    window: WindowName = "hann"
    center: bool = True

    def __post_init__(self) -> None:
        if self.n_fft < 1:
            raise ValueError(f"n_fft must be positive, got {self.n_fft}")
        if self.hop < 1:
            raise ValueError(f"hop_length must be positive, got {self.hop}")
        if self.window not in WINDOW_NAMES:
            raise ValueError(f"unknown window {self.window!r}; choose from {WINDOW_NAMES}")

    @property
    def hop(self) -> int:
        """`hop_length`, or `n_fft // 4` when it is unset (at least 1)."""
        return max(1, self.n_fft // 4) if self.hop_length is None else self.hop_length


class Stft(Protocol):
    """STFT stage: `(y, sr, config)` to a complex array of shape `(1 + n_fft // 2, n_frames)`."""

    def __call__(self, y: RealArray, sr: int, config: StftConfig, /) -> ComplexArray: ...


def stft(y: RealArray, sr: int, config: StftConfig, /) -> ComplexArray:
    """Our STFT: float64, our periodic window, unnormalized `numpy.fft.rfft`.

    `sr` does not enter the arithmetic (bins are indexed, not in Hz); it is part of the
    Protocol so every stage takes the sample rate explicitly.
    """
    if sr <= 0:
        raise ValueError(f"sr must be positive, got {sr}")
    if y.ndim != 1:
        raise ValueError(f"y must be 1-D, got shape {y.shape}")
    n_fft, hop = config.n_fft, config.hop
    x = np.asarray(y, dtype=np.float64)
    if config.center:
        x = np.pad(x, n_fft // 2, mode="constant")
    if len(x) < n_fft:
        raise ValueError(f"signal of {len(x)} samples is shorter than n_fft={n_fft}")
    # Row m of `frames` is x[m*hop : m*hop + n_fft]; a view, nothing is copied until the product.
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop]
    windowed = frames * get_window(config.window, n_fft)
    return np.fft.rfft(windowed, axis=1).T
