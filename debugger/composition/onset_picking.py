"""The onset picking implementations: our greedy picker, and librosa's through `reference/`."""

from chordp.dsp.onsets import OnsetPicking, pick_onsets
from debugger.composition.common import StageImplementations
from reference.librosa_onsets import librosa_pick_onsets

OUR_ONSET_PICKING: OnsetPicking = pick_onsets
STAGE = StageImplementations(
    {"ours": OUR_ONSET_PICKING, "librosa": librosa_pick_onsets}, "ours", "librosa"
)
