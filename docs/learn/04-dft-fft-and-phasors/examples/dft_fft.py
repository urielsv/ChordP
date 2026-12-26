"""Learning code: a matrix DFT and a recursive radix-2 FFT. The core calls `numpy.fft` instead.

Both use numpy's convention, $X[k] = \\sum_n x[n]\\, e^{-2\\pi i k n / N}$, with no scaling.
"""

import numpy as np


def dft_bin(x: np.ndarray, k: int) -> complex:
    """One output of the DFT: the samples times a phasor that makes k turns backwards, summed."""
    n = np.arange(len(x))
    phasor = np.exp(-2j * np.pi * k * n / len(x))
    return complex(np.sum(x * phasor))


def dft_matrix(n: int) -> np.ndarray:
    """The $N \\times N$ matrix whose row $k$ is the phasor $e^{-2\\pi i k m / N}$."""
    idx = np.arange(n)
    return np.exp(-2j * np.pi * np.outer(idx, idx) / n)


def naive_dft(x: np.ndarray) -> np.ndarray:
    """The DFT as N correlations with phasors: one matrix-vector product, O(N^2). Any length."""
    x = np.asarray(x, dtype=np.complex128)
    return dft_matrix(len(x)) @ x


def fft_radix2(x: np.ndarray) -> np.ndarray:
    """Recursive Cooley-Tukey FFT. Splits into even and odd samples; O(N log N).

    Raises ValueError unless the length is a power of two (1, 2, 4, 8, ...).
    """
    x = np.asarray(x, dtype=np.complex128)
    n = len(x)
    if n == 0 or n & (n - 1) != 0:
        raise ValueError(f"fft_radix2 needs a length that is a power of two, got {n}")
    if n == 1:
        return x.copy()
    even = fft_radix2(x[0::2])  # DFT of length N/2 of the even samples
    odd = fft_radix2(x[1::2])  # DFT of length N/2 of the odd samples
    twiddle = np.exp(-2j * np.pi * np.arange(n // 2) / n) * odd  # N/2 multiplications
    return np.concatenate([even + twiddle, even - twiddle])  # N additions


def multiplications_naive(n: int) -> int:
    """Complex multiplications of the matrix product: every output uses every input."""
    return n * n


def multiplications_radix2(n: int) -> int:
    """Complex multiplications of `fft_radix2`, counted with the same recursion.

    T(1) = 0 and T(N) = 2 T(N/2) + N/2, which solves to (N/2) log2(N).
    """
    if n == 1:
        return 0
    return 2 * multiplications_radix2(n // 2) + n // 2
