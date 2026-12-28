"""The HPSS implementations: ours, and librosa (the oracle) through `reference/`."""

from chordp.dsp.hpss import Hpss, hpss
from debugger.composition.common import StageImplementations
from reference.librosa_hpss import librosa_hpss

OUR_HPSS: Hpss = hpss
ORACLE_HPSS: Hpss = librosa_hpss
STAGE = StageImplementations({"ours": OUR_HPSS, "librosa": ORACLE_HPSS}, "ours", "librosa")
