"""Analysis windows from their closed forms: rectangular, Hann, Hamming and Blackman.

Hann, Hamming and Blackman are sums of cosines (the "generalized cosine" family):

    w[k] = a0 - a1 cos(2 pi k / M) + a2 cos(4 pi k / M),   k = 0 .. N-1

`M = N` for a periodic window (the DFT-even form used before an FFT) and `M = N - 1`
for a symmetric one (the filter-design form). The periodic window of length N is the
first N samples of the symmetric window of length N + 1.
"""

from collections.abc import Callable
from typing import Final, Literal, get_args

import numpy as np
import numpy.typing as npt

Window = npt.NDArray[np.float64]
WindowName = Literal["rectangular", "hann", "hamming", "blackman"]
WINDOW_NAMES: Final[tuple[WindowName, ...]] = get_args(WindowName)


def _cosine_sum(n: int, periodic: bool, a0: float, a1: float, a2: float = 0.0) -> Window:
    if n < 0:
        raise ValueError(f"window length must be non-negative, got {n}")
    if n <= 1:
        return np.ones(n, dtype=np.float64)
    m = n if periodic else n - 1
    phase = 2.0 * np.pi * np.arange(n, dtype=np.float64) / m
    return a0 - a1 * np.cos(phase) + a2 * np.cos(2.0 * phase)


def rectangular(n: int, *, periodic: bool = True) -> Window:
    """All ones. `periodic` is accepted for a uniform signature and changes nothing."""
    return _cosine_sum(n, periodic, 1.0, 0.0)


def hann(n: int, *, periodic: bool = True) -> Window:
    """`0.5 - 0.5 cos(2 pi k / M)`. Zero at the ends of the symmetric form."""
    return _cosine_sum(n, periodic, 0.5, 0.5)


def hamming(n: int, *, periodic: bool = True) -> Window:
    """`0.54 - 0.46 cos(2 pi k / M)`. Does not reach zero at the ends (0.08)."""
    return _cosine_sum(n, periodic, 0.54, 0.46)


def blackman(n: int, *, periodic: bool = True) -> Window:
    """`0.42 - 0.5 cos(2 pi k / M) + 0.08 cos(4 pi k / M)`."""
    return _cosine_sum(n, periodic, 0.42, 0.5, 0.08)


_BUILDERS: Final[dict[WindowName, Callable[..., Window]]] = {
    "rectangular": rectangular,
    "hann": hann,
    "hamming": hamming,
    "blackman": blackman,
}


def get_window(name: WindowName, n: int, *, periodic: bool = True) -> Window:
    """Window `name` of length `n`. Periodic by default, like librosa's `fftbins=True`."""
    try:
        builder = _BUILDERS[name]
    except KeyError:
        raise ValueError(f"unknown window {name!r}; choose from {WINDOW_NAMES}") from None
    return builder(n, periodic=periodic)
