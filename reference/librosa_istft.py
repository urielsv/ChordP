"""librosa adapter for the `Istft` Protocol. Oracle only: `chordp` never imports this."""

import librosa
import numpy as np

from chordp.dsp.stft import ComplexArray, RealArray, StftConfig
from reference.librosa_stft import LIBROSA_WINDOW


def librosa_istft(
    spec: ComplexArray, sr: int, config: StftConfig, length: int | None = None, /
) -> RealArray:
    """`librosa.istft` with our config mapped onto its arguments, in float64.

    Where no window reaches a sample, librosa returns it unnormalized instead of raising.
    """
    del sr  # librosa.istft has no sample-rate argument
    return librosa.istft(
        spec,
        n_fft=config.n_fft,
        hop_length=config.hop,
        window=LIBROSA_WINDOW[config.window],
        center=config.center,
        length=length,
        dtype=np.float64,
    )
