"""Constant-Q transform, behind a stage Protocol: bins spaced like musical notes.

The STFT uses one frame length for every bin. The CQT gives each bin its own, always the same
number of cycles `Q` of the bin's frequency, so a low bin gets a long window and a high bin a
short one:

    f_k  = fmin 2^(k / b)                           b bins per octave
    Q    = 1 / (2^(1/b) - 1)                        f_k over the distance to the next bin
    N_k  = Q sr / f_k                               samples, rounded to an odd number
    C[k, m] = sum_n w_k[n] y[m H + n - N_k // 2] e^{-i 2 pi f_k (n - N_k // 2) / sr} / sum_n w_k[n]

`H` is the hop. Conventions:

- **Normalization.** Each bin is a weighted mean (Brown's 1 / N_k, with the gain of the window
  divided out). A sine of amplitude A on bin k reads A / 2 there, whatever N_k is. That holds to
  0.3 % for Hann and Blackman in every default bin. With the rectangular window the side lobes
  catch the mirror image close to Nyquist, and the last bins are up to 10 % off (Hamming: 1 %).
  librosa's default is this value times sqrt(Q sr / f_k).
- **Edges of the clip.** Frame m is centered on sample m H and the signal is zero outside the
  clip. Within half a window of an edge a steady tone therefore reads low, down to half at frame 0.
- **Nyquist.** By default the last bin is the last one whose main lobe ends below sr / 2. Above
  that, a tone and its mirror image at negative frequency fall in the same bin and interfere.
  `n_bins` can ask for those bins anyway, as long as f_k < sr / 2.

`Cqt` is the contract. `cqt_direct` is the formula above (Brown 1991) and the reference;
`cqt_kernel` gets the same numbers from one FFT per frame (Brown and Puckette 1992).
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Final, Protocol

import numpy as np
import numpy.typing as npt

from chordp.dsp.stft import ComplexArray, RealArray
from chordp.dsp.windows import WINDOW_NAMES, WindowName, get_window

IntArray = npt.NDArray[np.int64]

C2_HZ: Final = 440.0 * 2.0 ** (-33 / 12)  # 65.41 Hz, 33 semitones below A4

# Null-to-null width of each window's main lobe, in DFT bins (sr / N_k Hz each). See chapter 05.
_MAIN_LOBE_BINS: Final[dict[WindowName, int]] = {
    "rectangular": 2,
    "hann": 4,
    "hamming": 4,
    "blackman": 6,
}


@dataclass(frozen=True)
class CqtConfig:
    """Everything a CQT implementation needs besides the signal and its sample rate.

    The default is three bins per semitone from C2, so every note is centered on a bin.
    `n_bins=None` means up to the last bin whose main lobe ends below the Nyquist frequency.
    """

    fmin: float = C2_HZ
    bins_per_octave: int = 36
    n_bins: int | None = None
    hop_length: int = 512
    window: WindowName = "hann"

    def __post_init__(self) -> None:
        if not 0.0 < self.fmin < np.inf:
            raise ValueError(f"fmin must be positive, got {self.fmin}")
        if self.bins_per_octave < 1:
            raise ValueError(f"bins_per_octave must be positive, got {self.bins_per_octave}")
        if self.n_bins is not None and self.n_bins < 1:
            raise ValueError(f"n_bins must be positive, got {self.n_bins}")
        if self.hop_length < 1:
            raise ValueError(f"hop_length must be positive, got {self.hop_length}")
        if self.window not in WINDOW_NAMES:
            raise ValueError(f"unknown window {self.window!r}; choose from {WINDOW_NAMES}")

    @property
    def q(self) -> float:
        """Cycles of f_k in the window of bin k, the same for every bin: 51.4 by default."""
        return 1.0 / (2.0 ** (1.0 / self.bins_per_octave) - 1.0)


class Cqt(Protocol):
    """CQT stage: `(y, sr, config)` to a complex array of shape `(n_bins, 1 + len(y) // hop)`."""

    def __call__(self, y: RealArray, sr: int, config: CqtConfig, /) -> ComplexArray: ...


def cqt_frequencies(sr: int, config: CqtConfig) -> RealArray:
    """Center frequency of every bin, in Hz. Raises ValueError if one is not below Nyquist."""
    if sr <= 0:
        raise ValueError(f"sr must be positive, got {sr}")
    nyquist = sr / 2.0
    n_bins = config.n_bins
    if n_bins is None:
        # A main lobe of L bins of sr / N_k = f_k / Q Hz ends at f_k (1 + L / (2 Q)).
        lobe_end = 1.0 + _MAIN_LOBE_BINS[config.window] / (2.0 * config.q)
        octaves = np.log2(nyquist / (config.fmin * lobe_end))
        n_bins = 1 + int(np.floor(config.bins_per_octave * octaves))
        if n_bins < 1:
            raise ValueError(
                f"no bin from fmin={config.fmin:g} Hz fits below Nyquist ({nyquist:g})"
            )
    freqs = config.fmin * 2.0 ** (np.arange(n_bins) / config.bins_per_octave)
    if freqs[-1] >= nyquist:
        raise ValueError(f"the last bin, {freqs[-1]:g} Hz, is not below Nyquist ({nyquist:g} Hz)")
    return freqs


def cqt_window_lengths(sr: int, config: CqtConfig) -> IntArray:
    """N_k = Q sr / f_k for every bin, rounded to the nearest odd number of samples.

    Odd, so that there is a middle sample to put on the frame's time, where the phasor has angle 0.
    The window is periodic, so its peak falls half a sample after it, as in librosa.
    """
    exact = config.q * sr / cqt_frequencies(sr, config)
    return 2 * np.floor(exact / 2.0).astype(np.int64) + 1


def analysis_kernel(f: float, length: int, sr: int, window: WindowName) -> ComplexArray:
    """What multiplies the signal: a window that adds up to 1, times the phasor at -f.

    The phase is zero at the middle sample, the time of the frame.
    """
    n = np.arange(length) - length // 2
    w = get_window(window, length)
    phasor = np.exp(-2j * np.pi * f * n / sr)
    return np.asarray(w / w.sum() * phasor, dtype=np.complex128)


def _check_signal(y: RealArray) -> RealArray:
    if y.ndim != 1:
        raise ValueError(f"y must be 1-D, got shape {y.shape}")
    if len(y) == 0:
        raise ValueError("y is empty")
    return np.asarray(y, dtype=np.float64)


def cqt_direct(y: RealArray, sr: int, config: CqtConfig, /) -> ComplexArray:
    """The CQT as it is defined: one sum per bin and frame. The reference for `cqt_kernel`."""
    freqs, lengths = cqt_frequencies(sr, config), cqt_window_lengths(sr, config)
    x = _check_signal(y)
    hop = config.hop_length
    out = np.empty((len(freqs), 1 + len(x) // hop), dtype=np.complex128)
    for k, (f, length) in enumerate(zip(freqs, lengths, strict=True)):
        kernel = analysis_kernel(f, length, sr, config.window)
        # Zeros on both sides, so that padded[m * hop] is half a window before sample m * hop.
        padded = np.pad(x, (length // 2, length))
        for m in range(out.shape[1]):
            out[k, m] = np.sum(kernel * padded[m * hop : m * hop + length])
    return out


# --- The fast version ---

KERNEL_THRESHOLD: Final = 1e-3  # -60 dB: smaller values of a spectral kernel are dropped
_BLOCK_FRAMES: Final = 64  # frames transformed at once, which bounds the memory


@dataclass(frozen=True)
class _SpectralKernel:
    """The values of one bin's spectral kernel that survive the threshold.

    An FFT of real samples is only computed at bins 0 .. n_fft / 2. The value at a negative
    frequency is the conjugate of its mirror image, so `mirror_bins` are read conjugated.
    """

    bins: IntArray
    values: ComplexArray
    mirror_bins: IntArray
    mirror_values: ComplexArray


# Two entries: the config in use and the previous one. With the slow side lobes of the rectangular
# window almost nothing is dropped, and one entry takes about 100 MB (Hann: 4 MB).
@lru_cache(maxsize=2)
def _spectral_kernels(
    sr: int, config: CqtConfig, threshold: float
) -> tuple[int, tuple[_SpectralKernel, ...]]:
    """The FFT size that holds the longest window, and one spectral kernel per bin.

    Parseval's identity moves the sum of the definition to the frequency domain:

        sum_n x[n] g[n] = (1 / n_fft) sum_j X[j] G[-j]

    A windowed phasor is a narrow peak around its own frequency, so almost all of G is nearly
    zero and only a few products per bin are left.
    """
    freqs, lengths = cqt_frequencies(sr, config), cqt_window_lengths(sr, config)
    n_fft = 2 ** int(np.ceil(np.log2(lengths[0])))
    kernels: list[_SpectralKernel] = []
    for f, length in zip(freqs, lengths, strict=True):
        g = np.zeros(n_fft, dtype=np.complex128)
        start = n_fft // 2 - length // 2  # the middle sample goes to the middle of the frame
        g[start : start + length] = analysis_kernel(f, length, sr, config.window)
        # numpy's ifft is (1 / n_fft) sum_n g[n] e^{+i 2 pi j n / n_fft}, which is G[-j] / n_fft.
        spectrum = np.fft.ifft(g)
        magnitude = np.abs(spectrum)
        kept = np.flatnonzero(magnitude >= threshold * magnitude.max())
        positive, negative = kept[kept <= n_fft // 2], kept[kept > n_fft // 2]
        kernels.append(
            _SpectralKernel(positive, spectrum[positive], n_fft - negative, spectrum[negative])
        )
    return n_fft, tuple(kernels)


def cqt_kernel(
    y: RealArray, sr: int, config: CqtConfig, /, *, threshold: float = KERNEL_THRESHOLD
) -> ComplexArray:
    """The CQT from one FFT per frame, shared by all the bins (Brown and Puckette 1992).

    `threshold` is relative to the peak of each spectral kernel. Dropping what is below it is the
    only approximation: with 0 the result equals `cqt_direct` up to rounding. The kernels are
    cached, since they depend on the config and not on the signal.
    """
    n_fft, kernels = _spectral_kernels(sr, config, threshold)
    x = _check_signal(y)
    hop = config.hop_length
    padded = np.pad(x, (n_fft // 2, n_fft))
    n_frames = 1 + len(x) // hop
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop][:n_frames]
    out = np.empty((len(kernels), n_frames), dtype=np.complex128)
    for start in range(0, n_frames, _BLOCK_FRAMES):
        block = slice(start, start + _BLOCK_FRAMES)
        spectra = np.fft.rfft(frames[block], axis=1)
        for k, kernel in enumerate(kernels):
            out[k, block] = spectra[:, kernel.bins] @ kernel.values
            if len(kernel.mirror_bins):
                out[k, block] += spectra[:, kernel.mirror_bins].conj() @ kernel.mirror_values
    return out
