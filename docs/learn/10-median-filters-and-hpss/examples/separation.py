"""HPSS on a clip, start to end, and a score for how close a part is to the truth."""

import numpy as np

from chordp.dsp.hpss import HpssConfig, hpss
from chordp.dsp.istft import istft
from chordp.dsp.stft import RealArray, StftConfig, stft

SR = 22_050


def separate(
    y: RealArray, config: HpssConfig | None = None, stft_config: StftConfig | None = None
) -> tuple[RealArray, RealArray]:
    """The harmonic and percussive clips of `y`, each as long as `y`."""
    stft_config = stft_config or StftConfig()
    parts = hpss(stft(y, SR, stft_config), SR, config or HpssConfig())
    harmonic, percussive = (istft(part, SR, stft_config, len(y)) for part in parts)
    return harmonic, percussive


def sdr_db(truth: RealArray, estimate: RealArray) -> float:
    """Signal-to-distortion ratio: the energy of the truth over that of the error, in dB."""
    return float(10 * np.log10(np.sum(truth**2) / np.sum((truth - estimate) ** 2)))


def energy_share(part: RealArray, whole: RealArray) -> float:
    """The energy of `part` as a fraction of that of `whole`."""
    return float(np.sum(part**2) / np.sum(whole**2))
