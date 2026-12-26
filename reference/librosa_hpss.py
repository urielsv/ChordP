"""librosa adapter for the `Hpss` Protocol. Oracle only: `chordp` never imports this."""

import librosa

from chordp.dsp.hpss import HpssConfig, HpssParts
from chordp.dsp.stft import ComplexArray


def librosa_hpss(spec: ComplexArray, sr: int, config: HpssConfig, /) -> HpssParts:
    """`librosa.decompose.hpss` with our config mapped onto its arguments.

    librosa takes (harmonic, percussive) kernels and returns the parts with the input's phase.
    """
    del sr  # librosa.decompose.hpss has no sample-rate argument
    harmonic, percussive = librosa.decompose.hpss(
        spec,
        kernel_size=(config.kernel_harmonic, config.kernel_percussive),
        power=config.power,
        margin=config.margin,
    )
    return HpssParts(harmonic, percussive)
