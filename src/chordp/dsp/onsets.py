"""Onset detection by spectral flux: two stages behind Protocols, and the time of a frame.

Onset strength turns a magnitude spectrogram into one number per frame, the log-magnitude
spectral flux:

    L[k, m]  = max(20 log10 max(|X[k, m]|, AMIN), peak - range_db)
    flux[m]  = (1/K) sum_k max(0, L[k, m] - L[k, m - lag])

The frames before the clip are silence (magnitude 0), so the first frames are compared with
silence and a sound that starts with the clip is an onset. `peak` is the largest L of the clip.

Onset picking turns that curve into frame indices: the curve is scaled to [0, 1], and a frame is
an onset if it is the largest value in a short window, sits `delta` above the local mean (the
adaptive threshold), and comes more than `wait` after the previous onset. The rule is the greedy
peak picker of Böck, Krebs and Schedl (2012), the one librosa uses.

The time of a flux value (`flux_times`). A rise first shows in the frame that first holds the
new sound, and the samples that frame adds over the frame before start at the end of that
frame. Each value gets the time of the first of those samples, whatever the lag; the frames
compared with the silence before the clip get 0. librosa gives the last of those samples,
one hop later. The center of frame m is n_fft / 2 - hop before our time: giving a value that
time moves every onset 23 ms earlier at n_fft = 2048 and hop = 512, and the bench's mean
error from -4.9 ms to -28.1 ms, more than half of the ±50 ms tolerance.

The core never picks an implementation (ADR 0002): `detect_onsets` takes the STFT, the strength
and the picking stages as arguments.
"""

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

from chordp.dsp.stft import RealArray, Stft, StftConfig

IntArray = npt.NDArray[np.int64]

AMIN = 1e-5  # magnitudes below this are taken as this, so that log10 never sees 0


@dataclass(frozen=True)
class OnsetStrengthConfig:
    """`lag`: how many frames back the flux compares with. `range_db`: the log floor, in dB
    below the peak of the clip, so that near-silent bins do not add noise to the flux."""

    lag: int = 1
    range_db: float = 80.0

    def __post_init__(self) -> None:
        if self.lag < 1:
            raise ValueError(f"lag must be at least 1, got {self.lag}")
        if not (math.isfinite(self.range_db) and self.range_db > 0.0):
            raise ValueError(f"range_db must be finite and positive, got {self.range_db}")


class OnsetStrength(Protocol):
    """Onset strength stage: a magnitude spectrogram `(bins, frames)` to one value per frame."""

    def __call__(self, magnitude: RealArray, config: OnsetStrengthConfig, /) -> RealArray: ...


SILENCE_DB = 20.0 * math.log10(AMIN)  # what a magnitude of 0 becomes: -100 dB


def log_magnitude(magnitude: RealArray, range_db: float) -> tuple[RealArray, float]:
    """20 log10 |X| in dB, floored `range_db` below the largest value, and that floor.

    The floor is never below `SILENCE_DB`, so silence sits on it.
    """
    db = 20.0 * np.log10(np.maximum(np.asarray(magnitude, dtype=np.float64), AMIN))
    floor = max(SILENCE_DB, float(db.max(initial=SILENCE_DB)) - range_db)
    return np.maximum(db, floor), floor


def spectral_flux(magnitude: RealArray, config: OnsetStrengthConfig, /) -> RealArray:
    """Our onset strength: the mean over bins of the rectified rise of the log magnitude."""
    if magnitude.ndim != 2:
        raise ValueError(f"magnitude must be 2-D (bins, frames), got shape {magnitude.shape}")
    if np.any(magnitude < 0.0) or not np.all(np.isfinite(magnitude)):
        raise ValueError("magnitude must be finite and non-negative")
    db, floor = log_magnitude(magnitude, config.range_db)
    # The `lag` frames before the clip are silence, which the log puts on the floor.
    before = np.full((db.shape[0], config.lag), floor)
    previous = np.concatenate([before, db], axis=1)[:, : db.shape[1]]
    return np.maximum(db - previous, 0.0).mean(axis=0)


@dataclass(frozen=True)
class PickingWindows:
    """The picking windows in frames, around frame n and inclusive.

    n is a candidate if it is the largest of frames n - pre_max to n + post_max, and above
    `delta` plus the mean of frames n - pre_avg to n + post_avg. After an onset, the next `wait`
    frames are skipped.
    """

    pre_max: int
    post_max: int
    pre_avg: int
    post_avg: int
    wait: int


@dataclass(frozen=True)
class OnsetPickingConfig:
    """The picking windows in seconds, and `delta`, the height above the local mean of a curve
    scaled to [0, 1]. The defaults are librosa's, from a large search by its authors."""

    pre_max_s: float = 0.03
    post_max_s: float = 0.0
    pre_avg_s: float = 0.1
    post_avg_s: float = 0.1
    delta: float = 0.07
    wait_s: float = 0.03

    def __post_init__(self) -> None:
        for name in ("pre_max_s", "post_max_s", "pre_avg_s", "post_avg_s", "wait_s", "delta"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f"{name} must be finite and not negative, got {value}")

    def windows(self, frame_rate: float) -> PickingWindows:
        """The windows in whole frames at `frame_rate` frames per second, to the nearest frame.

        librosa rounds down instead. At its default hop both give the same frames, but at a hop
        of 1024 (21.5 frames per second) rounding down makes 30 ms zero frames: every frame is
        then the largest of its window, and one rise gives several onsets.
        """

        def frames(seconds: float) -> int:
            return math.floor(seconds * frame_rate + 0.5)

        return PickingWindows(
            frames(self.pre_max_s),
            frames(self.post_max_s),
            frames(self.pre_avg_s),
            frames(self.post_avg_s),
            frames(self.wait_s),
        )


class OnsetPicking(Protocol):
    """Onset picking stage: a strength curve and its frames per second to onset frame indices."""

    def __call__(
        self, envelope: RealArray, frame_rate: float, config: OnsetPickingConfig, /
    ) -> IntArray: ...


def normalize(envelope: RealArray) -> RealArray:
    """The curve moved and scaled to [0, 1]. A flat curve becomes zeros."""
    x = np.asarray(envelope, dtype=np.float64)
    if x.size == 0:
        return x.copy()
    span = float(x.max() - x.min())
    return (x - x.min()) / span if span > 0.0 else np.zeros_like(x)


def adaptive_threshold(normalized: RealArray, windows: PickingWindows, delta: float) -> RealArray:
    """`delta` plus the mean of the window around each frame; windows stop at the ends."""
    x = normalized
    n = np.arange(len(x))
    lo = np.maximum(n - windows.pre_avg, 0)
    hi = np.minimum(n + windows.post_avg + 1, len(x))
    sums = np.concatenate([[0.0], np.cumsum(x)])
    return (sums[hi] - sums[lo]) / (hi - lo) + delta


def pick_onsets(envelope: RealArray, frame_rate: float, config: OnsetPickingConfig, /) -> IntArray:
    """Our picker: greedy, from the first frame on, as in Böck, Krebs and Schedl (2012)."""
    if envelope.ndim != 1:
        raise ValueError(f"envelope must be 1-D, got shape {envelope.shape}")
    if not (math.isfinite(frame_rate) and frame_rate > 0.0):
        raise ValueError(f"frame_rate must be positive, got {frame_rate}")
    x = normalize(envelope)
    if not np.any(x):
        return np.zeros(0, dtype=np.int64)
    w = config.windows(frame_rate)
    threshold = adaptive_threshold(x, w, config.delta)
    onsets: list[int] = []
    n = 0
    while n < len(x):
        local = x[max(n - w.pre_max, 0) : n + w.post_max + 1]
        if x[n] == local.max() and x[n] >= threshold[n]:
            onsets.append(n)
            n += w.wait + 1
        else:
            n += 1
    return np.array(onsets, dtype=np.int64)


def flux_times(n_frames: int, sr: int, stft_config: StftConfig, *, lag: int) -> RealArray:
    """The time, in seconds, of each flux value: the earliest a change it sees can have started.

    Frame m starts at m*hop - pad (pad = n_fft // 2 with `center`, else 0), so frame m - 1 ends
    at (m - 1)*hop - pad + n_fft. A rise first shows in the frame that first holds the new sound,
    and the samples that frame adds over the one before start there. That holds for any `lag`:
    a longer lag keeps the rise for more frames, but the picker takes the first of them.

    The first `lag` frames are compared with the silence before the clip, which holds no
    samples, so for them the earliest time is the first sample of the clip: 0.

    This is a convention, chosen by measuring. The picker takes the first frame that beats the
    one before it and passes the threshold, which is usually the first frame holding the sound.
    The Hann window is near zero at its edges, so when the sound starts late in that frame's
    block the frame can be too weak to pass, and the next one is taken. With hop = n_fft / 4,
    a tone from silence is found within one hop of its start (tests/test_onsets.py).
    """
    pad = stft_config.n_fft // 2 if stft_config.center else 0
    m = np.arange(n_frames)
    times = ((m - 1) * stft_config.hop - pad + stft_config.n_fft) / sr
    times[: min(lag, n_frames)] = 0.0
    return times


def usable_frames(n_samples: int, stft_config: StftConfig) -> int:
    """How many frames, from the first, end inside the clip.

    With `center` the last frames run into the zeros after the clip. If the clip still sounds
    there, the cut is a click that spreads over every bin and the flux rises: the end of a clip
    looks like an onset. The picker only gets the frames before, so a real strum in the last
    n_fft / 2 samples is often lost too: at the defaults, a strum 10 ms before the end is found
    in 25 % of tries, at 20 ms in 75 %, from 30 ms always (chapter 09).
    """
    pad = stft_config.n_fft // 2 if stft_config.center else 0
    last = (n_samples + pad - stft_config.n_fft) // stft_config.hop
    return max(last + 1, 0)


@dataclass(frozen=True)
class OnsetDetection:
    """What `detect_onsets` found, and the curve it found it on."""

    times: RealArray  # onset times in seconds
    frames: IntArray  # their frame indices
    envelope: RealArray  # onset strength of every frame
    envelope_times: RealArray  # `flux_times` of the envelope
    usable: int  # the frames given to the picker; later ones run past the end of the clip


def detect_onsets(
    y: RealArray,
    sr: int,
    *,
    stft: Stft,
    strength: OnsetStrength,
    picking: OnsetPicking,
    stft_config: StftConfig | None = None,
    strength_config: OnsetStrengthConfig | None = None,
    picking_config: OnsetPickingConfig | None = None,
) -> OnsetDetection:
    """The onsets of a clip: STFT, onset strength, then picking, each one passed in."""
    stft_config = stft_config or StftConfig()
    strength_config = strength_config or OnsetStrengthConfig()
    picking_config = picking_config or OnsetPickingConfig()
    envelope = strength(np.abs(stft(y, sr, stft_config)), strength_config)
    usable = min(usable_frames(len(y), stft_config), len(envelope))
    frames = picking(envelope[:usable], sr / stft_config.hop, picking_config)
    times = flux_times(len(envelope), sr, stft_config, lag=strength_config.lag)
    # The first `lag` frames all have time 0, so with a long lag the picker can take two of
    # them for one sound that starts with the clip. Picks at the same time are one onset.
    _, first = np.unique(times[frames], return_index=True)
    frames = frames[np.sort(first)]
    return OnsetDetection(times[frames], frames, envelope, times, usable)
