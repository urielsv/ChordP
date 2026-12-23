"""Composition root: the only module that picks the STFT implementations.

Everything else in the debugger receives an `Stft` and does not know which one it got
([ADR 0002](../docs/adr/0002-stages-are-protocols-injected-by-the-caller.md)). The oracle is
librosa through the adapter in `reference/`; `chordp` never imports it.
"""

from chordp.dsp.stft import Stft, stft
from reference.librosa_stft import librosa_stft

OUR_STFT: Stft = stft
ORACLE_STFT: Stft = librosa_stft
