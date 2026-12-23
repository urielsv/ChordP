"""WAV writer: mono, 16-bit PCM, stdlib `wave` only. Reading is out of scope."""

import wave
from pathlib import Path
from typing import BinaryIO

import numpy as np

from chordp.synth.signals import Signal


def write_wav(path: str | Path | BinaryIO, y: Signal, *, sr: int) -> None:
    """Write `y` (samples in [-1, 1]) as a mono 16-bit PCM WAV file or to a binary file object.

    Samples are scaled by 32768 and rounded, so 1.0 saturates at 32767. A sample outside
    [-1, 1] raises instead of being clipped silently.
    """
    if y.ndim != 1:
        raise ValueError(f"y must be 1-D (mono), got shape {y.shape}")
    if sr <= 0:
        raise ValueError(f"sr must be positive, got {sr}")
    if y.size and np.max(np.abs(y)) > 1.0:
        raise ValueError("samples out of range [-1, 1]")
    pcm = np.clip(np.round(y * 32768.0), -32768, 32767).astype("<i2")
    target: str | BinaryIO = str(path) if isinstance(path, str | Path) else path
    with wave.open(target, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(pcm.tobytes())
