"""The inverse STFT implementations: ours, and librosa (the oracle) through `reference/`."""

from chordp.dsp.istft import Istft, istft
from debugger.composition.common import StageImplementations
from reference.librosa_istft import librosa_istft

OUR_ISTFT: Istft = istft
ORACLE_ISTFT: Istft = librosa_istft
STAGE = StageImplementations({"ours": OUR_ISTFT, "librosa": ORACLE_ISTFT}, "ours", "librosa")
