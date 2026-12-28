"""The note-estimation implementations. librosa has no equivalent, so the stage has no oracle."""

from chordp.pitch.notes import NoteEstimator, harmonic_summation
from debugger.composition.common import StageImplementations

OUR_NOTES: NoteEstimator = harmonic_summation
STAGE = StageImplementations({"harmonic-summation": OUR_NOTES}, "harmonic-summation")
