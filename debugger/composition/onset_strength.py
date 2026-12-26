"""The onset strength implementations: our spectral flux, and librosa's through `reference/`."""

from chordp.dsp.onsets import OnsetStrength, spectral_flux
from debugger.composition.common import StageImplementations
from reference.librosa_onsets import librosa_onset_strength

OUR_ONSET_STRENGTH: OnsetStrength = spectral_flux
STAGE = StageImplementations(
    {"ours": OUR_ONSET_STRENGTH, "librosa": librosa_onset_strength}, "ours", "librosa"
)
