"""The CQT implementations: our two, and librosa (the oracle) through the adapter in `reference/`.

The fast one is what the views use unless told otherwise. `OUR_CQT` and `ORACLE_CQT` are for the
doc figures, which always compare the same two.
"""

from chordp.dsp.cqt import Cqt, cqt_direct, cqt_kernel
from debugger.composition.common import StageImplementations
from reference.librosa_cqt import librosa_cqt

OUR_CQT: Cqt = cqt_kernel
ORACLE_CQT: Cqt = librosa_cqt
STAGE = StageImplementations(
    {"kernel": OUR_CQT, "direct": cqt_direct, "librosa": ORACLE_CQT}, "kernel", "librosa"
)
