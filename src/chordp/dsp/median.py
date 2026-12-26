"""Median filter along one axis of an array.

Each output value is the median of the `size` values centered on it: sort them and take the
middle one. A value that lasts less than half the window never is the middle one, so spikes
vanish while steady stretches and steps stay.

Edges. Before filtering, each line is extended by `size // 2` values on both sides by mirroring
it, edge value included (`d c b a | a b c d | d c b a`). This is numpy's `"symmetric"` pad and
scipy's `mode="reflect"`, the one `librosa.decompose.hpss` uses. A line shorter than the
extension is mirrored again and again. scipy 1.18 gets this wrong for some line lengths once the
kernel is about eight times longer than the line (the half kernel four times): only when the
spectrogram is shorter than an eighth of the kernel.
"""

import numpy as np

from chordp.dsp.stft import RealArray


def median_filter(x: RealArray, size: int, *, axis: int) -> RealArray:
    """`x` median-filtered along `axis` with a window of `size` values (odd)."""
    if size < 1 or size % 2 == 0:
        raise ValueError(f"size must be odd and positive, got {size}")
    half = size // 2
    lines = np.moveaxis(x, axis, -1)
    out = np.empty_like(lines)
    # One line at a time: the windows of a whole spectrogram at once would not fit in memory.
    for index in np.ndindex(lines.shape[:-1]):
        padded = np.pad(lines[index], half, mode="symmetric")
        windows = np.lib.stride_tricks.sliding_window_view(padded, size)
        # `partition` puts the middle value where a full sort would, without sorting the rest.
        out[index] = np.partition(windows, half, axis=-1)[:, half]
    return np.moveaxis(out, -1, axis)
