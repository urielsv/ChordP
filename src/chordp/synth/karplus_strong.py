"""Extended Karplus-Strong (Jaffe and Smith 1983): a plucked string as a digital waveguide.

The string is a loop: a delay line of N samples, a loss filter, a dispersion allpass and a
fractional-delay allpass. A pluck is a burst of noise that circulates in the loop.

Tuning is done on the phase delay of the whole loop at the first partial. The loop sounds at the
frequency where its total phase delay equals one period, so we make that delay exactly
`sr / f1` samples, with f1 = f0 sqrt(1 + B), the first partial of the additive model.
"""

from dataclasses import dataclass

import numpy as np

from chordp.synth.signals import Signal, num_samples

_LN_1000 = float(np.log(1000.0))
LOSS_DELAY = 0.5  # samples; the phase delay of the loss filter (1 + z^-1) / 2 at every frequency.
DISPERSION_SECTIONS = 8
# Partials used to fit the dispersion allpass: the first few, and only below sr / 4.
_FIT_MAX_PARTIALS = 12
_FIT_MAX_FREQ_RATIO = 0.25


def allpass_phase_delay(a: float, freq: float, *, sr: int) -> float:
    """Phase delay in samples at `freq` of A(z) = (a + z^-1) / (1 + a z^-1).

    tan(w tau / 2) = (1 - a) / (1 + a) * tan(w / 2), with w = 2 pi freq / sr. At w -> 0 the
    delay is (1 - a) / (1 + a) and at Nyquist it is 1. For a < 0 the delay is above 1 sample at
    low frequencies and falls towards 1 as the frequency rises, which is the dispersion we need.
    """
    w = 2.0 * np.pi * freq / sr
    return float(2.0 / w * np.arctan((1.0 - a) / (1.0 + a) * np.tan(w / 2.0)))


def allpass_for_delay(delay: float, freq: float, *, sr: int) -> float:
    """Coefficient a whose allpass has phase delay exactly `delay` samples at `freq`.

    Inverts `allpass_phase_delay`. Valid while 0 < delay and 2 pi freq delay / sr < pi.
    """
    w = 2.0 * np.pi * freq / sr
    if delay <= 0.0 or w * delay >= np.pi:
        raise ValueError(f"no allpass has phase delay {delay} at {freq} Hz for sr={sr}")
    c = float(np.tan(w * delay / 2.0) / np.tan(w / 2.0))
    return (1.0 - c) / (1.0 + c)


def dispersion_coefficient(
    f0: float, b: float, *, sr: int, sections: int = DISPERSION_SECTIONS
) -> float:
    """Coefficient `a` of the dispersion allpass (used `sections` times in cascade) for stiffness B.

    A loop whose partials are at f_n needs a phase delay of sr / (f0 sqrt(1 + B n^2)) samples
    at f_n. The delay line and the loss filter have the same delay at every frequency, so the
    dispersion cascade has to supply the differences between partials. We choose the `a` in
    [0, 1) that minimizes the squared error of those differences over the first partials
    (grid search, then two refinements), which is a least-squares fit.
    """
    if b < 0.0:
        raise ValueError(f"b must not be negative, got {b}")
    if b == 0.0:
        return 0.0
    n = np.arange(1, _FIT_MAX_PARTIALS + 1, dtype=np.float64)
    freqs = n * f0 * np.sqrt(1.0 + b * n * n)
    keep = freqs < _FIT_MAX_FREQ_RATIO * sr
    n, freqs = n[keep], freqs[keep]
    if len(n) < 2:
        return 0.0
    needed = sr / (f0 * np.sqrt(1.0 + b * n * n))
    needed = needed - needed[0]
    w = 2.0 * np.pi * freqs / sr

    def cost(a: Signal) -> Signal:
        c = (1.0 - a[:, None]) / (1.0 + a[:, None])
        delay = sections * 2.0 / w * np.arctan(c * np.tan(w / 2.0))
        err = (delay - delay[:, :1]) - needed
        return np.asarray((err * err).sum(axis=1), dtype=np.float64)

    lo, hi = -0.999, 0.0
    best = 0.0
    for _ in range(3):
        grid = np.linspace(lo, hi, 401)
        best = float(grid[int(np.argmin(cost(grid)))])
        step = (hi - lo) / 400.0
        lo, hi = max(-0.999, best - step), min(0.0, best + step)
    return best


@dataclass(frozen=True)
class LoopDesign:
    """The numbers that define one string's loop."""

    delay_line: int  # N, in samples
    fractional_coeff: float  # allpass coefficient; 0.0 when the delay is an integer
    dispersion_coeff: float  # coefficient of each of the dispersion sections
    sections: int
    loss_gain: float  # rho, the gain of the loss filter rho (1 + z^-1) / 2
    loop_delay: float  # total phase delay at f1, in samples


def design_loop(
    f0: float,
    b: float,
    *,
    sr: int,
    decay_time: float = 3.0,
    fractional: bool = True,
    dispersion: bool = True,
    sections: int = DISPERSION_SECTIONS,
) -> LoopDesign:
    """Choose the loop that sounds at f1 = f0 sqrt(1 + B) with a T60 of `decay_time` seconds.

    With `fractional=True` an allpass supplies the part of the delay that is not a whole
    number of samples, so the loop delay at f1 is exactly sr / f1. With `fractional=False`
    the delay line is rounded to a whole number of samples, which is plain Karplus-Strong and
    leaves a pitch error.
    """
    if f0 <= 0.0:
        raise ValueError(f"f0 must be positive, got {f0}")
    if decay_time <= 0.0:
        raise ValueError(f"decay_time must be positive, got {decay_time}")
    f1 = f0 * float(np.sqrt(1.0 + b))
    a_disp = dispersion_coefficient(f0, b, sr=sr, sections=sections) if dispersion else 0.0
    disp_delay = sections * allpass_phase_delay(a_disp, f1, sr=sr) if a_disp != 0.0 else 0.0
    wanted = sr / f1 - LOSS_DELAY - disp_delay  # what the delay line and its allpass must supply
    if fractional:
        n_line = int(np.floor(wanted - 0.5))  # leaves a fraction in [0.5, 1.5)
        a_frac = allpass_for_delay(wanted - n_line, f1, sr=sr) if n_line >= 1 else 0.0
    else:
        n_line = round(wanted)
        a_frac = 0.0
    if n_line < 1:
        raise ValueError(f"f0={f0} Hz is too high for sr={sr}: the delay line would be empty")
    frac_delay = allpass_phase_delay(a_frac, f1, sr=sr) if a_frac != 0.0 else 0.0
    loop_delay = n_line + frac_delay + LOSS_DELAY + disp_delay
    # |(1 + e^-jw) / 2| = cos(w / 2); pick rho so that the loop gain at f1 gives the wanted T60.
    w1 = 2.0 * np.pi * f1 / sr
    per_round_trip = 10.0 ** (-3.0 / (decay_time * f1))
    rho = min(1.0, per_round_trip / float(np.cos(w1 / 2.0)))
    return LoopDesign(n_line, a_frac, a_disp, sections if a_disp != 0.0 else 0, rho, loop_delay)


def karplus_strong(
    f0: float,
    b: float,
    *,
    sr: int,
    duration: float,
    rng: np.random.Generator,
    decay_time: float = 3.0,
    fractional: bool = True,
    dispersion: bool = True,
) -> Signal:
    """A plucked string: noise from `rng` circulating in the loop of `design_loop`.

    The excitation is white noise with its mean removed, so the loop holds no DC. The
    reference implementation is a plain per-sample loop.
    """
    d = design_loop(
        f0, b, sr=sr, decay_time=decay_time, fractional=fractional, dispersion=dispersion
    )
    total = num_samples(sr, duration)
    noise = rng.uniform(-1.0, 1.0, size=d.delay_line)
    noise -= noise.mean()
    y = np.zeros(total, dtype=np.float64)
    # Allpass states (previous input, previous output): dispersion sections, then fractional one.
    chain = [d.dispersion_coeff] * d.sections + ([d.fractional_coeff] if d.fractional_coeff else [])
    x_prev = [0.0] * len(chain)
    o_prev = [0.0] * len(chain)
    u_prev = 0.0
    n_line = d.delay_line
    rho_half = 0.5 * d.loss_gain
    for i in range(total):
        u = y[i - n_line] if i >= n_line else 0.0
        v = rho_half * (u + u_prev)
        u_prev = u
        for k, a in enumerate(chain):
            o = a * v + x_prev[k] - a * o_prev[k]
            x_prev[k] = v
            o_prev[k] = o
            v = o
        y[i] = v + (noise[i] if i < n_line else 0.0)
    return y
