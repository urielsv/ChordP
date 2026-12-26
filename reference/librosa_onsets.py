"""librosa adapters for the onset Protocols. Oracle only: `chordp` never imports this."""

import librosa
import numpy as np

from chordp.dsp.onsets import AMIN, IntArray, OnsetPickingConfig, OnsetStrengthConfig
from chordp.dsp.stft import RealArray


def librosa_onset_strength(magnitude: RealArray, config: OnsetStrengthConfig, /) -> RealArray:
    """`librosa.onset.onset_strength` on our log magnitude, with our convention at the start.

    `power_to_db` of |X|^2 with `top_db=range_db` is our floored log magnitude (amin is squared
    because it applies to power). `center=False` keeps one value per input frame: librosa's
    `center=True` would shift the curve by `n_fft // (2 hop)` frames, which belongs to the time
    of a frame and not to the strength. librosa sets the first `lag` values to 0; we compare
    them with silence, so `lag` silent frames are put in front and their values dropped.
    """
    power = np.concatenate(
        [np.zeros((magnitude.shape[0], config.lag)), np.asarray(magnitude) ** 2], axis=1
    )
    db = librosa.power_to_db(power, ref=1.0, amin=AMIN**2, top_db=config.range_db)
    envelope = librosa.onset.onset_strength(
        S=db, lag=config.lag, max_size=1, center=False, detrend=False, aggregate=np.mean
    )
    return np.asarray(envelope[config.lag :], dtype=np.float64)


def librosa_pick_onsets(
    envelope: RealArray, frame_rate: float, config: OnsetPickingConfig, /
) -> IntArray:
    """`librosa.onset.onset_detect` on the curve, with our windows resolved to frames.

    librosa's `post_max` and `post_avg` exclude their last frame, so they get ours plus one.
    `onset_detect` scales the curve to [0, 1] itself (`normalize=True`); it cannot take an
    empty curve, which has no onsets.
    """
    if len(envelope) == 0:
        return np.zeros(0, dtype=np.int64)
    w = config.windows(frame_rate)
    onsets = librosa.onset.onset_detect(
        onset_envelope=np.asarray(envelope, dtype=np.float64),
        normalize=True,
        units="frames",
        pre_max=w.pre_max,
        post_max=w.post_max + 1,
        pre_avg=w.pre_avg,
        post_avg=w.post_avg + 1,
        delta=config.delta,
        wait=w.wait,
    )
    return np.asarray(onsets, dtype=np.int64)
