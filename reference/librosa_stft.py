"""librosa adapter for the `Stft` Protocol. Oracle only: `chordp` never imports this."""

import librosa
import numpy as np

from chordp.dsp.stft import ComplexArray, RealArray, StftConfig
from chordp.dsp.windows import WindowName

# Our window names to scipy's, which librosa passes through (periodic: `fftbins=True`).
_LIBROSA_WINDOW: dict[WindowName, str] = {
    "rectangular": "boxcar",
    "hann": "hann",
    "hamming": "hamming",
    "blackman": "blackman",
}


def librosa_stft(y: RealArray, sr: int, config: StftConfig, /) -> ComplexArray:
    """`librosa.stft` with our config mapped onto its arguments, in complex128.

    `pad_mode="constant"` is librosa 1.1's default, set explicitly so a change of
    default cannot move the oracle.
    """
    del sr  # librosa.stft has no sample-rate argument
    return librosa.stft(
        y,
        n_fft=config.n_fft,
        hop_length=config.hop,
        window=_LIBROSA_WINDOW[config.window],
        center=config.center,
        pad_mode="constant",
        dtype=np.complex128,
    )
