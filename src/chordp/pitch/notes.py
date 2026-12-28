"""Several simultaneous notes from one spectrum: harmonic summation with cancellation.

After Klapuri (2006), "Multiple fundamental frequency estimation by summing harmonic amplitudes".
A note at f0 has partials near f0, 2 f0, 3 f0... so a candidate f0 is scored by adding what the
spectrum holds near its multiples:

    salience(f0) = sum over n of  g(f0, n) * (largest peak within the tolerance of n f0)
    g(f0, n)     = (f0 + alpha) / (n f0 + beta)

The best candidate becomes a note, a part of its partials is cancelled, and the search repeats on
what is left. Nothing tells the stage how many notes there are. After j notes the score is

    S(j) = (salience_1 + ... + salience_j) / j^gamma

and it stops at the first note that does not raise S.

`NoteEstimator` is the contract. It takes magnitudes and the frequency of each bin, so it knows no
transform. `harmonic_summation` is ours; librosa has no equivalent.

Differences from the paper:

- It scores refined spectral peaks and not bins, which is what frees it from the bin spacing.
- It compresses all magnitudes by one exponent; the paper whitens the spectrum in 30 bands.
- alpha, beta and d were fitted by the paper on 93 ms frames. Here they are used, not fitted
  again, on frames four times longer (the bench's 372 ms).
- A partial may be 35 cents away from n f0, at every n. The paper allows about one bin.
- The f0 of a note is the weighted mean of f_n / n over its partials, not the best candidate.
- Partials above the last scored one are cancelled by what their neighbours predict, a simplified
  form of Klapuri (2003): two neighbours instead of an octave-wide triangular window, and only
  above partial 20 instead of on every partial. The 2006 paper does not say how many partials it
  scores or what happens above them.
- A candidate within 50 cents of a found note is skipped, so two unisons are one note.
- gamma is 0.67 and not 0.70: with that extra cancellation, 0.70 loses the top strings of chords.
- There are at most 6 notes, and none if the best candidate does not stand out from the median one.
- The frames of a strum are joined first, by their mean power. The paper reads one frame.

Cancelling a share d g of what is left at each peak is the paper's update, written as a product.
"""

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from chordp.dsp.stft import RealArray
from chordp.pitch.peaks import PeakConfig, SpectralPeaks, find_peaks

SAME_PITCH_CENTS = 50.0  # two notes this close are one pitch: two strings in unison count once


@dataclass(frozen=True)
class NoteConfig:
    """Settings of the note stage.

    `alpha_hz`, `beta_hz` and `cancellation` are the paper's values, fitted on 93 ms frames.
    `polyphony_exponent` is 0.70 there, found empirically. We use 0.67, for the recall of chords: on
    development chord shapes 0.70 finds 78 % of the notes of additive 6-pitch chords, and 0.67 finds
    84 %. The price is that 0.67 is on the edge. It is 0.007 above what clean strings with 1/n
    partials need to be one note, and less ideal strings cross it: 18 of 96 drawn strings with
    slopes n^-0.7 to n^-1.3 and 45 of 144 with +-30 % random amplitudes give two notes, against 0
    and 14 at 0.70. It must be measured again on real guitar recordings.

    `tolerance_cents` is how far a partial may be from n times the candidate f0. It has to cover
    inharmonicity and detuned octaves, and stay under half a semitone. The candidate moves to where
    it reaches most, so the partials of one note may span twice the tolerance.

    `min_prominence` tells a note from noise at any level. In 60 draws each, white and pink noise of
    0.1 to 5 s and single clicks stayed under 1.57. The development voicings stay above 1.85, and
    with white noise as strong as the strum 71 of 72 stay above 1.6. Three things pass anyway.
    Noise with a steep slope, such as brown noise: its few loud low peaks do look like a note. Noise
    shorter than 0.1 s: 36 of 60 draws of 50 ms give notes. And any spectrum whose median salience
    is 0, because it has few peaks: that is right for a sine, but nothing was tested.
    """

    f_min: float = 78.0  # Hz. Almost a semitone under the low E, for a flat string
    f_max: float = 1360.0  # Hz. A quarter tone above fret 24 of the high E
    candidate_step_cents: float = 10.0
    harmonics: int = 20
    max_partial_hz: float = 6000.0
    tolerance_cents: float = 35.0
    peak_range_db: float = 50.0
    compression: float = 0.5  # peak magnitudes are raised to this power
    alpha_hz: float = 52.0
    beta_hz: float = 320.0
    cancellation: float = 0.89  # d, the share of g * peak that a note removes
    polyphony_exponent: float = 0.67  # gamma: 0 never stops, 1 stops as soon as it can
    min_prominence: float = 1.6  # best salience over the median one, for the first note
    max_notes: int = 6  # a guitar has six strings

    def __post_init__(self) -> None:
        checks = {
            "f_min": self.f_min > 0.0,
            "f_max": self.f_max > self.f_min,
            "candidate_step_cents": self.candidate_step_cents > 0.0,
            "harmonics": self.harmonics >= 1,
            "max_partial_hz": self.max_partial_hz > self.f_min,
            "tolerance_cents": 0.0 < self.tolerance_cents <= SAME_PITCH_CENTS,
            "peak_range_db": self.peak_range_db > 0.0,
            "compression": 0.0 < self.compression <= 1.0,
            "alpha_hz": self.alpha_hz >= 0.0,
            "beta_hz": self.beta_hz >= 0.0,
            "cancellation": self.cancellation >= 0.0,
            "polyphony_exponent": 0.0 <= self.polyphony_exponent <= 1.0,
            "min_prominence": self.min_prominence >= 0.0,
            "max_notes": self.max_notes >= 1,
        }
        for name, ok in checks.items():
            value = getattr(self, name)
            if not ok or not math.isfinite(value):
                raise ValueError(f"{name} is out of range: {value}")


@dataclass(frozen=True)
class MatchedPartial:
    """A peak that a note claims as its partial `number`."""

    number: int
    peak: int  # index into the peaks
    cancelled: float  # removed from the residual of that peak


@dataclass(frozen=True)
class Iteration:
    """One round of the search: what was left, how it scored, what was chosen and cancelled."""

    residual: RealArray  # compressed magnitude of each peak before this round, 1 = loudest peak
    salience: RealArray  # one value per candidate
    peak_salience: float  # the largest one
    f0_hz: float  # the chosen note, refined from its partials
    partials: tuple[MatchedPartial, ...]
    score: float  # S(j)
    accepted: bool  # False for the round that made it stop


@dataclass(frozen=True)
class NoteEstimate:
    """The notes, in the order they were found, and how they were found."""

    frequencies: tuple[float, ...]  # Hz
    peaks: SpectralPeaks
    candidates_hz: RealArray
    iterations: tuple[Iteration, ...]


class NoteEstimator(Protocol):
    """Note stage: `(magnitudes, frequencies, config)`, one entry per bin, to the notes.

    `frequencies` are in Hz and increasing, with any spacing.
    """

    def __call__(
        self, magnitudes: RealArray, frequencies: RealArray, config: NoteConfig, /
    ) -> NoteEstimate: ...


def frame_rms(magnitudes: RealArray) -> RealArray:
    """One spectrum for a segment: the root mean square of each bin (row) over its frames."""
    if magnitudes.ndim != 2 or magnitudes.shape[1] == 0:
        raise ValueError(f"need bins x frames with some frames, got shape {magnitudes.shape}")
    return np.sqrt(np.mean(magnitudes**2, axis=1, dtype=np.float64))


def candidate_frequencies(config: NoteConfig) -> RealArray:
    """The f0 grid: from `f_min` to `f_max`, `candidate_step_cents` apart."""
    span = 1200.0 * math.log2(config.f_max / config.f_min)
    steps = np.arange(int(span / config.candidate_step_cents) + 1)
    grid = config.f_min * np.exp2(steps * config.candidate_step_cents / 1200.0)
    return np.asarray(grid, dtype=np.float64)


def partial_weights(f0: RealArray, config: NoteConfig) -> RealArray:
    """g(f0, n), one row per f0 and one column per n = 1, 2... Zero above `max_partial_hz`."""
    n = np.arange(1, config.harmonics + 1)
    partial_hz = f0[:, None] * n
    weights = (f0[:, None] + config.alpha_hz) / (partial_hz + config.beta_hz)
    return np.where(partial_hz <= config.max_partial_hz, weights, 0.0)


def harmonic_summation(
    magnitudes: RealArray, frequencies: RealArray, config: NoteConfig, /
) -> NoteEstimate:
    """Our estimator: peaks, then rounds of scoring, choosing and cancelling."""
    peaks = find_peaks(magnitudes, frequencies, PeakConfig(config.peak_range_db))
    candidates = candidate_frequencies(config)
    if len(peaks.frequencies) == 0:
        return NoteEstimate((), peaks, candidates, ())

    weights = partial_weights(candidates, config)
    n = np.arange(1, config.harmonics + 1)
    candidate_cents = 1200.0 * np.log2(candidates)
    harmonic_cents = 1200.0 * np.log2(n)
    peak_cents = 1200.0 * np.log2(peaks.frequencies)
    expected = candidate_cents[:, None] + harmonic_cents  # candidate x harmonic
    # in_reach[c, h, p]: peak p is close enough to be harmonic h of candidate c.
    in_reach = np.abs(expected[:, :, None] - peak_cents) <= config.tolerance_cents

    residual = (peaks.magnitudes / peaks.magnitudes.max()) ** config.compression
    free = np.ones(len(candidates), dtype=bool)  # candidates that are not a note already found
    iterations: list[Iteration] = []
    total = best_score = 0.0
    while len(iterations) < config.max_notes and free.any():
        reached = np.where(in_reach, residual, 0.0)  # candidate x harmonic x peak
        strongest = reached.max(axis=2)
        salience = np.where(free, (weights * strongest).sum(axis=1), 0.0)
        peak_salience = float(salience.max())
        if peak_salience <= 0.0:
            break
        c = int(np.argmax(salience))

        # The candidate grid is coarse, so f0 comes from the partials: each one votes for
        # f_n / n, in cents, with the weight it had in the salience.
        matched = np.flatnonzero(weights[c] * strongest[c] > 0.0)
        peak_of = reached[c].argmax(axis=1)[matched]
        votes = peak_cents[peak_of] - harmonic_cents[matched]
        f0_cents = float(np.average(votes, weights=(weights[c] * strongest[c])[matched]))
        f0_hz = 2.0 ** (f0_cents / 1200.0)

        partials: list[MatchedPartial] = []
        after = residual.copy()
        for h, p in zip(matched, peak_of, strict=True):
            share = min(1.0, config.cancellation * float(weights[c, h]))
            # `after`, because two harmonics can claim one peak where bins are too coarse.
            partials.append(MatchedPartial(int(n[h]), int(p), share * float(after[p])))
            after[p] -= partials[-1].cancelled
        for partial in _unscored_partials(after.copy(), peaks.frequencies, f0_hz, config):
            partials.append(partial)
            after[partial.peak] -= partial.cancelled

        total += peak_salience
        score = total / (len(iterations) + 1) ** config.polyphony_exponent
        accepted = score > best_score
        if not iterations:  # is anything playing? In noise all candidates score about the same
            accepted = peak_salience >= config.min_prominence * float(np.median(salience))
        iterations.append(
            Iteration(residual, salience, peak_salience, f0_hz, tuple(partials), score, accepted)
        )
        if not accepted:
            break
        best_score = score
        free &= np.abs(candidate_cents - f0_cents) > SAME_PITCH_CENTS
        residual = after

    notes = tuple(i.f0_hz for i in iterations if i.accepted)
    return NoteEstimate(notes, peaks, candidates, tuple(iterations))


def _unscored_partials(
    residual: RealArray, peak_hz: RealArray, f0_hz: float, config: NoteConfig
) -> list[MatchedPartial]:
    """The partials of a note above the last scored one, and what it explains of each.

    A candidate at 2 f0 would count partials 22, 24... 40 of this note with its own harmonics 11
    to 20. The weight g is so small up there that a share d g would leave them almost whole, and
    the octave of any string rich in partials would look played. So the partials next to each one
    say how strong it should be: their mean is cancelled, and what stands out above it stays,
    because an octave that was played raises the even partials and not the odd ones.

    This is a simplified form of the spectral smoothness of Klapuri (2003), which averages over an
    octave-wide triangular window and applies it to every partial of the note.
    """
    number = np.round(peak_hz / f0_hz)
    in_range = (number > config.harmonics) & (peak_hz <= config.max_partial_hz)
    cents_off = 1200.0 * np.abs(np.log2(peak_hz / (np.maximum(number, 1.0) * f0_hz)))
    p = np.flatnonzero(in_range & (cents_off <= config.tolerance_cents))
    if len(p) < 3:
        return []
    level = residual[p]
    beside = np.concatenate([level[1:2], level, level[-2:-1]])  # each end has one neighbour
    expected = 0.5 * (beside[:-2] + beside[2:])
    return [
        MatchedPartial(int(number[i]), int(i), float(min(residual[i], e)))
        for i, e in zip(p, expected, strict=True)
    ]
