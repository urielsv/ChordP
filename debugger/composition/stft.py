"""The STFT implementations: ours, and librosa (the oracle) through the adapter in `reference/`.

`chordp` never imports librosa. `OUR_STFT` and `ORACLE_STFT` are for the doc figures, which
always compare the same two.
"""

from chordp.dsp.stft import Stft, stft
from debugger.composition.common import StageImplementations
from reference.librosa_stft import librosa_stft

OUR_STFT: Stft = stft
ORACLE_STFT: Stft = librosa_stft
STAGE = StageImplementations({"ours": OUR_STFT, "librosa": ORACLE_STFT}, "ours", "librosa")
