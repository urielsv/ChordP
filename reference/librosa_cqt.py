"""librosa adapter for the `Cqt` Protocol. Oracle only: `chordp` never imports this."""

import librosa
import numpy as np

from chordp.dsp.cqt import CqtConfig, cqt_frequencies
from chordp.dsp.stft import ComplexArray, RealArray
from reference.librosa_stft import LIBROSA_WINDOW


def librosa_cqt(y: RealArray, sr: int, config: CqtConfig, /) -> ComplexArray:
    """`librosa.cqt` with our config mapped onto its arguments, on our scale, in complex128.

    What is matched, so that librosa's recursive downsampling is the main difference left:

    - **Q.** librosa's is (r + 1) / (r - 1) with r = 2^(2/b), 1 % above Brown's 1 / (2^(1/b) - 1)
      at 36 bins per octave. `filter_scale` is the ratio of the two.
    - **Scale.** librosa multiplies by sqrt(Q sr / f_k), which is divided out here.
    - **Sparsity.** librosa drops the 1 % of each kernel's magnitude in its smallest values. 0
      keeps them all.
    - **Frames.** Halving an odd length can add a frame at the end, which is cut.

    What is not, and `tests/test_cqt.py` shows that these two explain the rest exactly:

    - librosa keeps only the non-negative frequencies of each kernel. With Hann and Blackman this
      shows in the last bins below Nyquist. The side lobes of Hamming and rectangular reach the
      negative frequencies from every bin.
    - Its window has the first sample moved to the other end. That sample is 0 for Hann and
      Blackman, and not for Hamming and rectangular.

    librosa raises a ValueError for bins whose band crosses the Nyquist frequency.
    """
    freqs = cqt_frequencies(sr, config)
    r = 2.0 ** (2.0 / config.bins_per_octave)
    c = librosa.cqt(
        y,
        sr=sr,
        hop_length=config.hop_length,
        fmin=config.fmin,
        n_bins=len(freqs),
        bins_per_octave=config.bins_per_octave,
        filter_scale=config.q * (r - 1.0) / (r + 1.0),
        sparsity=0.0,
        window=LIBROSA_WINDOW[config.window],
        scale=True,
        pad_mode="constant",
        dtype=np.complex128,
    )
    n_frames = 1 + len(y) // config.hop_length
    return c[:, :n_frames] / np.sqrt(config.q * sr / freqs)[:, None]
