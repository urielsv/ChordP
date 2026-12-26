"""Harmonic/percussive separation by median filtering (Fitzgerald 2010), behind a stage Protocol.

In a magnitude spectrogram a steady tone is a horizontal line (one bin, many frames) and a
click is a vertical one (one frame, many bins). So a median along time keeps the tones and
removes the clicks, and a median along frequency does the opposite:

    H = median of |X| over `kernel_harmonic` frames
    P = median of |X| over `kernel_percussive` bins

Each cell of X is then shared out by soft masks, so that both parts keep the phase of X:

    M_h = H^p / (H^p + (margin P)^p),    M_p = P^p / (P^p + (margin H)^p)

With `margin = 1` the masks add to 1 and the two parts add to X. A margin above 1 (Driedger et
al. 2014) asks a part to beat the other by that factor, and what neither wins is left out.
A cell where both medians are zero is split in halves at margin 1 (so the parts still add to X)
and left out otherwise, as librosa does.
"""

import math
from dataclasses import dataclass
from typing import NamedTuple, Protocol

import numpy as np

from chordp.dsp.median import median_filter
from chordp.dsp.stft import ComplexArray, RealArray


@dataclass(frozen=True)
class HpssConfig:
    """`kernel_harmonic` is in frames, `kernel_percussive` in bins; both odd.

    `power` is the exponent p of the masks: 1 shares by magnitude, 2 by power, and a large one
    approaches an all-or-nothing mask.

    The default kernels at n_fft = 2048, hop 512 and 22 050 Hz: 17 frames are 0.39 s, longer than
    a click; 31 bins are 334 Hz, wide enough to hold about three partials of a low note, so that
    the median falls between them.
    """

    kernel_harmonic: int = 17
    kernel_percussive: int = 31
    power: float = 2.0
    margin: float = 1.0

    def __post_init__(self) -> None:
        for name in ("kernel_harmonic", "kernel_percussive"):
            size = getattr(self, name)
            if size < 1 or size % 2 == 0:
                raise ValueError(f"{name} must be odd and positive, got {size}")
        if not 0 < self.power < math.inf:
            raise ValueError(f"power must be positive and finite, got {self.power}")
        if not 1 <= self.margin < math.inf:
            raise ValueError(f"margin must be at least 1 and finite, got {self.margin}")


class HpssParts(NamedTuple):
    """The two parts as STFTs, with the shape and the STFT config of the input."""

    harmonic: ComplexArray
    percussive: ComplexArray


class Hpss(Protocol):
    """HPSS stage: an STFT of shape `(n_bins, n_frames)` to its two parts."""

    def __call__(self, spec: ComplexArray, sr: int, config: HpssConfig, /) -> HpssParts: ...


def _soft_mask(own: RealArray, other: RealArray, power: float, margin: float) -> RealArray:
    """own^power / (own^power + (margin other)^power), safe for any size of the values."""
    rival = margin * other
    top = np.maximum(own, rival)
    silent = top < np.finfo(np.float64).tiny
    top[silent] = 1.0
    # Divided by the larger one first, so that the powers stay in [0, 1] and cannot overflow.
    a = (own / top) ** power
    b = (rival / top) ** power
    a[silent] = b[silent] = 1.0 if margin == 1 else 0.0
    total = a + b
    total[total == 0] = 1.0  # silent cells with a margin: 0 / 1
    return a / total


def hpss(spec: ComplexArray, sr: int, config: HpssConfig, /) -> HpssParts:
    """Our HPSS. `sr` does not enter the arithmetic (the kernels are in frames and bins)."""
    if sr <= 0:
        raise ValueError(f"sr must be positive, got {sr}")
    if spec.ndim != 2:
        raise ValueError(f"spec must be 2-D (bins, frames), got shape {spec.shape}")
    magnitude = np.abs(spec)
    harmonic = median_filter(magnitude, config.kernel_harmonic, axis=1)
    percussive = median_filter(magnitude, config.kernel_percussive, axis=0)
    return HpssParts(
        spec * _soft_mask(harmonic, percussive, config.power, config.margin),
        spec * _soft_mask(percussive, harmonic, config.power, config.margin),
    )
