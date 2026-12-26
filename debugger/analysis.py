"""Numbers behind the views: dB, downsampling caps, A/B metrics. No Dash, no Plotly."""

import base64
import io
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from chordp.dsp.stft import ComplexArray, RealArray
from chordp.synth.wav import write_wav

# Caps on what is sent to the browser. A 2 s clip at 22 050 Hz is 44 100 samples, and its
# default STFT is about 1025 x 173 = 177 000 cells; longer clips and finer hops go over the caps.
MAX_WAVEFORM_POINTS = 50_000
MAX_HEATMAP_CELLS = 200_000
# A 3D surface costs far more per cell than a heatmap (WebGL mesh, hover and lighting), so its
# cap is 10x lower: about 100 frequency rows by 200 time columns.
MAX_WATERFALL_CELLS = 20_000
FLOOR_DB = -400.0  # below float64 rounding of a 1e3-peak STFT (about -320 dB); used for zeros
SPECTROGRAM_RANGE_DB = 90.0  # the colour scale spans this many dB below the peak


def magnitude_db(x: ComplexArray, ref: float) -> RealArray:
    """20 log10(|x| / ref), floored at FLOOR_DB so zeros do not produce -inf."""
    mag = np.abs(x)
    return np.maximum(20.0 * np.log10(np.maximum(mag, 1e-300) / ref), FLOOR_DB)


def downsample_waveform(
    t: RealArray, y: RealArray, max_points: int = MAX_WAVEFORM_POINTS
) -> tuple[RealArray, RealArray]:
    """At most `max_points` points that keep the peaks: the min and max of each bucket.

    Taking every k-th sample would drop the extremes and show a smaller waveform than the real
    one, so each bucket contributes its lowest and highest sample, in time order.
    """
    if max_points < 2:
        raise ValueError(f"max_points must be at least 2, got {max_points}")
    if len(y) <= max_points:
        return t, y
    n_buckets = max_points // 2
    edges = np.linspace(0, len(y), n_buckets + 1).astype(int)
    xs = np.empty(2 * n_buckets)
    ys = np.empty(2 * n_buckets)
    for b in range(n_buckets):
        lo, hi = edges[b], edges[b + 1]
        i_min = lo + int(np.argmin(y[lo:hi]))
        i_max = lo + int(np.argmax(y[lo:hi]))
        first, second = sorted((i_min, i_max))
        xs[2 * b], ys[2 * b] = t[first], y[first]
        xs[2 * b + 1], ys[2 * b + 1] = t[second], y[second]
    return xs, ys


def downsample_heatmap(
    x: RealArray,
    y: RealArray,
    z: RealArray,
    max_cells: int = MAX_HEATMAP_CELLS,
) -> tuple[RealArray, RealArray, RealArray]:
    """Max-pool `z` (rows follow `y`, columns follow `x`) until it has at most `max_cells` cells.

    Max pooling keeps a narrow peak visible; averaging would blur it into its neighbours. The
    axis with more cells is pooled first so cells stay roughly as wide as they are tall.
    Coordinates of a pooled block are the mean of its members'.
    """
    if max_cells < 1:
        raise ValueError(f"max_cells must be positive, got {max_cells}")
    if z.shape != (len(y), len(x)):
        raise ValueError(f"z has shape {z.shape}, expected {(len(y), len(x))}")
    fy = fx = 1
    while -(-len(y) // fy) * -(-len(x) // fx) > max_cells:
        if -(-len(y) // fy) >= -(-len(x) // fx):
            fy += 1
        else:
            fx += 1
    if fy == fx == 1:
        return x, y, z
    rows = np.arange(0, len(y), fy)
    cols = np.arange(0, len(x), fx)
    pooled = np.maximum.reduceat(np.maximum.reduceat(z, rows, axis=0), cols, axis=1)
    y_out = np.add.reduceat(y, rows) / np.diff(np.append(rows, len(y)))
    x_out = np.add.reduceat(x, cols) / np.diff(np.append(cols, len(x)))
    return x_out, y_out, pooled


@dataclass(frozen=True)
class AbMetrics:
    """How far `a` is from `b` (the reference). Errors are absolute, in the transform's units."""

    max_error: float
    rms_error: float
    correlation: float  # Pearson, of the magnitudes; 1.0 when both are constant and equal


def ab_metrics(a: ComplexArray, b: ComplexArray) -> AbMetrics:
    """Max error, RMS error and correlation of two transforms of the same shape.

    The errors use the complex difference |a - b|. The correlation compares magnitudes, so it
    ignores phase and is 1.0 for any pair where one is a positive multiple of the other.
    """
    if a.shape != b.shape:
        raise ValueError(f"shapes differ: {a.shape} against {b.shape}")
    diff = np.abs(a - b)
    ma, mb = np.abs(a).ravel(), np.abs(b).ravel()
    if np.std(ma) == 0.0 or np.std(mb) == 0.0:
        corr = 1.0 if np.array_equal(ma, mb) else float("nan")
    else:
        corr = float(np.corrcoef(ma, mb)[0, 1])
    return AbMetrics(
        max_error=float(diff.max()) if diff.size else 0.0,
        rms_error=float(np.sqrt(np.mean(diff**2))) if diff.size else 0.0,
        correlation=corr,
    )


def wav_data_uri(y: npt.NDArray[np.float64], sr: int) -> str:
    """The clip as a `data:audio/wav;base64,...` URI, built in memory with our WAV writer."""
    buffer = io.BytesIO()
    write_wav(buffer, y, sr=sr)
    return "data:audio/wav;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def time_range_from_relayout(
    relayout: dict[str, object] | None, duration: float
) -> tuple[float, float]:
    """The visible time range in seconds, from a Plotly `relayoutData` dict.

    Zoom writes `xaxis.range[0]` and `xaxis.range[1]` (or `xaxisN.` for a linked subplot), and
    `xaxis.autorange` after a double click resets it. Anything else leaves the full clip.
    """
    full = (0.0, duration)
    if not relayout:
        return full
    for key, value in relayout.items():
        if key.startswith("xaxis") and key.endswith(".range[0]"):
            stop = relayout.get(key.replace("[0]", "[1]"))
            if isinstance(value, int | float) and isinstance(stop, int | float):
                return (max(0.0, float(value)), min(duration, float(stop)))
    return full


# The helix line sent to the browser is capped. The center of mass is always computed from every
# sample, so the cap changes how the line looks and never the number.
MAX_HELIX_POINTS = 4_000
# The line keeps at least this many samples per turn of the probe phasor, so that it is a smooth
# curve and not a polygon. For a fast probe the cap then leaves an excerpt of the clip.
MIN_POINTS_PER_TURN = 16


@dataclass(frozen=True)
class Helix:
    """The signal times a phasor. `t`, `re` and `im` are the (capped) line to draw."""

    t: RealArray
    re: RealArray
    im: RealArray
    center: complex  # mean of all the products: X(f) / N, with the DFT of chapter 04

    @property
    def magnitude(self) -> float:
        return abs(self.center)


def phasor_products(y: RealArray, sr: int, f: float) -> ComplexArray:
    """`y[n] * exp(-i 2 pi f n / sr)` for every sample. The mean is the DFT at `f`, over N."""
    n = np.arange(len(y))
    return (y * np.exp(-2j * np.pi * f * n / sr)).astype(np.complex128)


def helix(y: RealArray, sr: int, f: float, max_points: int = MAX_HELIX_POINTS) -> Helix:
    """The phasor helix of `y` at `f` Hz: points (t, Re, Im) and their center of mass.

    The line keeps every k-th product. k is the larger stride that still leaves
    `MIN_POINTS_PER_TURN` samples per turn of the probe, but never more than needed to fit the
    whole clip in `max_points`. For a fast probe the line is therefore the first `max_points`
    samples of the clip, an excerpt. It is a line and not a waveform, so the min/max buckets of
    `downsample_waveform` would not help. The center of mass uses all the products.
    """
    if max_points < 2:
        raise ValueError(f"max_points must be at least 2, got {max_points}")
    if len(y) == 0:
        raise ValueError("the clip is empty")
    products = phasor_products(y, sr, f)
    fit_whole_clip = -(-len(y) // max_points)  # ceiling division
    smooth = int(sr // (MIN_POINTS_PER_TURN * abs(f))) if f != 0.0 else fit_whole_clip
    idx = np.arange(0, len(y), max(1, min(fit_whole_clip, smooth)))[:max_points]
    return Helix(
        t=idx / sr,
        re=products[idx].real,
        im=products[idx].imag,
        center=complex(products.mean()),
    )
