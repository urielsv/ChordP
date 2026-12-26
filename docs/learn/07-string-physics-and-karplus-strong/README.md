# 07. String physics and Karplus-Strong

## What problem it solves in the project

Later phases need guitar audio whose answer is known exactly: which strings and frets sound, at which onsets, at which frequencies. This doc explains the physics behind that audio and the two synths of the **Synthetic bench** that produce it. The additive "ideal string" has exactly the partials of a stiff string. The extended Karplus-Strong string is a cheap simulation of the wave on the string, and it sounds like a pluck. The main lesson is that a real string's partials are not integer multiples of $f_0$, and that a digital model has to be tuned with fractional delays or it plays out of tune by up to 15 cents.

## Intuition (no formulas)

Pluck a string and a bump travels along it, bounces off the nut and the bridge and returns. The string repeats its motion every time the bump has made one round trip, so the pitch is the inverse of that round-trip time. A longer, heavier or looser string takes longer, and sounds lower.

A real string is also a little stiff, like a thin metal rod. Stiffness adds a restoring force that is strongest for tight bends, and the tight bends are the high partials. Those partials vibrate a little faster than a perfect string's, so they sit slightly above $2f_0, 3f_0, \dots$. A piano tuner stretches octaves for this reason. On a guitar the effect is small (a few cents on the low partials) but it is measurable, and it is a clue about which string played a note.

Karplus-Strong skips the physics of the continuous string and keeps only the round trip. A buffer holds the bump, and each lap through the buffer loses a little high-frequency energy, as a real string does against air and its own body.

## Math

**Wave equation.** For an ideal string of tension $T$ and linear density $\mu$, the displacement $y(x,t)$ obeys

$$\frac{\partial^2 y}{\partial t^2} = c^2 \frac{\partial^2 y}{\partial x^2}, \qquad c = \sqrt{T/\mu}.$$

Fixed at both ends, a string of length $L$ has the modes $\sin(n\pi x/L)$ with frequencies $f_n = n c / 2L = n f_0$. The partials are exact harmonics. The solution is also a sum of a wave going right and one going left, $y = r(t - x/c) + l(t + x/c)$, which is the picture Karplus-Strong uses.

**Stiffness.** A bending term adds a fourth derivative, $-\kappa^2 \,\partial^4 y/\partial x^4$, with $\kappa^2 = E I/\mu$ ($E$ the Young modulus, $I$ the second moment of the cross-section). For modes of the form $\sin(n\pi x/L)$ each fourth derivative brings a factor $(n\pi/L)^4$ and the frequency becomes

$$f_n = n f_0 \sqrt{1 + B n^2}, \qquad B = \frac{\pi^2 E I}{T L^2} \quad\text{(simply supported ends)}.$$

$B$ is the **inharmonicity** coefficient. Two things follow:

- For small $B$, $f_n \approx n f_0 (1 + B n^2 / 2)$, so the sharpening in cents is $\approx 865\, B\,(n^2-1)$ relative to the first partial. For $B = 3\cdot10^{-4}$ the 10th partial is about 26 cents sharp.
- $B \propto 1/(T L^2)$. Pressing a string at fret $k$ shortens it to $L_0 2^{-k/12}$ and so multiplies $B$ by about $2^{k/6}$ (a simplification: it keeps the tension fixed, and the synth uses it).

Note that with this law the first partial is at $f_0\sqrt{1+B}$, slightly above $f_0$. In this repo "exact $f_0$" is the $f_0$ of the formula, and the ground truth stores $B$ next to it.

**Karplus-Strong as a digital waveguide.** Write $r$ and $l$ as the two travelling waves. A lossless string with perfectly reflecting ends is a loop: the wave goes down, flips sign at the bridge, comes back and flips at the nut. Lump the whole loop into one delay line of $N$ samples and the losses into one filter $H(z)$:

$$Y(z) = E(z) + H(z)\, z^{-N} Y(z) \quad\Rightarrow\quad \frac{Y(z)}{E(z)} = \frac{1}{1 - H(z) z^{-N}}.$$

The loop sounds at the frequencies $\omega$ where its phase delay is one period, that is where $\omega\,\tau_\text{loop}(\omega) = 2\pi n$. Plain Karplus-Strong has $H(z) = \rho\,(1+z^{-1})/2$, a two-point average. It has three properties we use:

- The magnitude is $\rho\cos(\omega/2)$, so high partials die faster than low ones.
- The phase is linear: a constant delay of $0.5$ samples at every frequency.
- Hence $\tau_\text{loop} = N + 0.5$ samples and $f_1 = f_s/(N + 0.5)$.

Only integer $N$ is possible, so only the frequencies $f_s/(N+0.5)$ can be played.

**Fractional delay.** To make the loop delay $\tau = N + d$ with $d$ not an integer, add a first-order allpass $A(z) = \dfrac{a + z^{-1}}{1 + a z^{-1}}$. It has gain 1 at every frequency and a phase delay

$$\tau_a(\omega) = \frac{2}{\omega}\arctan\!\Big(\frac{1-a}{1+a}\tan\frac{\omega}{2}\Big).$$

At $\omega \to 0$ this is $(1-a)/(1+a)$, the usual formula $a = (1-d)/(1+d)$. The approximation degrades with frequency. Because the formula inverts in closed form, we can instead pick the $a$ whose delay is exactly $d$ at the frequency we care about:

$$\frac{1-a}{1+a} = \frac{\tan(\omega_1 d / 2)}{\tan(\omega_1 / 2)}.$$

This tunes the first partial exactly. We keep $d \in [0.5, 1.5)$, where $a$ is in $(-1, 0]$ and the filter is well behaved (Jaffe and Smith's recommendation).

**Dispersion.** To make partial $n$ sit at $f_n$, the loop's phase delay at $f_n$ must be $f_s / (f_0\sqrt{1+Bn^2})$ samples, which falls with $n$. An allpass with $a < 0$ has a phase delay that falls from $(1-a)/(1+a) > 1$ at low frequency to 1 at Nyquist. A cascade of $M$ identical sections supplies $M$ times that. We choose $a$ to minimize the squared error between the cascade's delay differences and the needed ones over the first 12 partials below $f_s/4$ (a least-squares fit by grid search). It is an approximation: a bounded, smooth delay curve cannot follow $1/\sqrt{1+Bn^2}$ at all frequencies.

**Loss.** $\rho$ is set so the loop gain at $f_1$ gives the wanted T60 (time to fall by 60 dB): $\rho \cos(\omega_1/2) = 10^{-3/(T_{60} f_1)}$.

## Physics / electronics / computing

- **Real values of $B$.** For a solid string of diameter $d$, $I \propto d^4$, so thick strings are stiffer, but they are also under more tension and wound strings are flexible. Measured values on guitars are of the order $10^{-5}$ to $10^{-3}$, larger for the plain high strings and for notes high on the neck. `OPEN_STRING_B` in `strings.py` holds illustrative values in that range, not measurements.
- **Why partials stay below Nyquist.** A partial above $f_s/2$ would alias ([chapter 03](../03-sampling-and-aliasing/README.md)) onto a frequency that is not a partial of the string. `partial_frequencies` drops them, and the additive synth never generates them. At 44 100 Hz the low E has about 260 partials below Nyquist at $B = 2\cdot10^{-5}$ (a few fewer once stiffness has pushed them up).
- **Cost.** The additive synth costs one sine per partial per sample. The loop costs about 10 operations per sample whatever the number of partials. The loop in `karplus_strong` is a plain Python loop, kept readable on purpose.
- **Loop delay budget.** The delay line must be at least 1 sample, so a note can be at most about $f_s/3$. That is far above any guitar note.
- **Excitation.** A white noise burst with its mean removed stands in for the pluck. It has no pick position and no finger model.

## How it translates to code

| Math | Code |
|---|---|
| $f_s$ | `sr` |
| $f_0$, $B$ | `f0`, `b` (`NoteTruth.f0_hz`, `.inharmonicity`) |
| $f_n = n f_0\sqrt{1+Bn^2}$ | `partial_frequencies(f0, b, sr=...)` |
| $N$ | `LoopDesign.delay_line` |
| $a$ of the fractional allpass | `LoopDesign.fractional_coeff`, `allpass_for_delay` |
| $\tau_a(\omega)$ | `allpass_phase_delay` |
| $a$ and $M$ of the dispersion cascade | `dispersion_coefficient`, `DISPERSION_SECTIONS` (8) |
| $\rho$ | `LoopDesign.loss_gain` |
| $T_{60}$ | `decay_time` |

- Strings, tuning, $B$ model, partials: `src/chordp/synth/strings.py`.
- Additive synth: `src/chordp/synth/additive.py`. Partial $n$ has amplitude $1/n$, a random phase and a T60 of $T_{60,1}/(1 + 0.25(n-1))$.
- Karplus-Strong: `src/chordp/synth/karplus_strong.py`. `design_loop` computes the numbers, `karplus_strong` runs the loop. `fractional=False` rounds the delay line and drops the allpass: that is plain Karplus-Strong.
- Chords and ground truth: `src/chordp/synth/chord.py`. `render_chord(config, sr=..., seed=...)` returns the clip and a tuple of frozen `NoteTruth` records. `truth_to_json` and `truth_from_json` round-trip them.
- Measurement code (not in the core): `docs/learn/07-string-physics-and-karplus-strong/examples/measure.py`.
- Figure builder: `ks_pitch_error` in [`debugger/figures/synth.py`](../../../debugger/figures/synth.py).

Choices with alternatives:

- **String numbering.** String 0 is the lowest (E2), string 5 the highest (E4). Tabs number the other way around. We index like an array, in tuning order.
- **`f0` is the formula's $f_0$.** The alternative is to define $f_0$ as the lowest partial, $f_0\sqrt{1+B}$. We keep the formula as written, so the tests can check partials against it with no extra step. The first partial is $865 B$ cents above $f_0$ (0.03 cents for $B = 3\cdot10^{-5}$, 1 cent for $B = 1.2\cdot10^{-3}$). `cents_offset` is the detune only.
- **Tuning the first partial exactly** (instead of the DC approximation of the allpass). It costs one `tan` and makes the error of the first partial zero by construction. The other partials depend on the dispersion fit.
- **Dispersion by fitting delay differences**, not by matching phase, because the delay line and the allpass already fix the delay at $f_1$.
- **Ground-truth schema.** The JSON is `{"schema_version": 1, "notes": [...]}` with the fields `string, fret, midi, onset_s, f0_hz, inharmonicity, cents_offset`. A learned model will read this, so names carry their units and the version is explicit. Notes are listed in strum order. A note whose onset is after the end of the clip stays in the list.
- **Reproducibility.** One `numpy.random.default_rng(seed)` is shared by the notes, consumed in strum order. Positions are sorted first, so their order in the config does not matter.
- **Strum.** Notes are `strum_ms` apart in string order: "down" starts at string 0, "up" at string 5. Each note rings to the end of the clip. The clip is scaled to a peak of 0.9.

## Reproducible experiment

```bash
uv run python -m debugger.export ks-pitch-error            # seed 0 by default
uv run python docs/learn/07-string-physics-and-karplus-strong/examples/measure.py   # a table
```

The first command writes `docs/figures/07-string-physics-and-karplus-strong/ks-pitch-error.png` (it needs Chrome for Kaleido; run `uv run plotly_get_chrome` once if it is missing). The seed picks the noise burst. The figure plays one note per semitone from E2 to E6 with $B = 0$, measures the first partial and plots measured minus target.

![Pitch error of Karplus-Strong with integer and fractional delay](../../figures/07-string-physics-and-karplus-strong/ks-pitch-error.png)

What to observe:

- Left: the integer-delay error (blue) swings between about $-15$ and $+12$ cents and grows with frequency. Rounding $N + 0.5$ to a whole number of samples makes an error of up to half a sample, and half a sample is a larger fraction of the period when the period is short. The bound is about $865 f_0 / f_s$ cents: 1.6 cents at 82 Hz, 19.6 cents at 1 kHz. The pattern is a sawtooth in disguise: it restarts each time $N$ changes.
- Left: the fractional-delay error (red) is a flat line at zero.
- Right: the same red curve in millicents. It stays below 2 millicents (0.002 cents). It drifts negative with frequency most likely because the decay and the window bias the peak estimate a little (not checked further), since the tuning is exact by construction at the first partial.

Tolerances used in `tests/test_synth.py`:

- Additive partials match the formula within 0.1 cents (measured: below 0.01), up to the 15th partial, for $B$ from 0 to 0.01.
- Fractional-delay Karplus-Strong lands within 0.01 cents of the target (measured: below 0.002).
- Integer-delay error is above 3 cents at and above 196 Hz, and at least 10 times the fractional error at every frequency tested.

**Not done here:** `uv run pre-commit install` is not part of this experiment.

Measured accuracy of the dispersion fit, with the first 10 partials and the cents between the measured partial and $f_n$ (`measure.py`, 8 sections, seed 0):

| $f_0$ (Hz) | $B$ | worst error over partials 2 to 10 |
|---|---|---|
| 82.4 | $2\cdot10^{-5}$ | 0.01 cents |
| 196 | $1\cdot10^{-4}$ | 0.17 cents |
| 330 | $3\cdot10^{-4}$ | 1.0 cents |
| 659 | $1.2\cdot10^{-3}$ | 6.0 cents |

Without the dispersion allpass the error at the 10th partial for the third row would be about 25 cents.

To listen to a strummed G chord:

```python
from chordp.synth.chord import ChordConfig, render_chord
from chordp.synth.wav import write_wav

config = ChordConfig(((0, 3), (1, 2), (2, 0), (3, 0), (4, 3), (5, 3)), synth="karplus-strong")
y, truth = render_chord(config, sr=44100, seed=0)
write_wav("g-chord.wav", y, sr=44100)
```

## A/B against librosa (if applicable)

Not applicable: librosa has no string synth, and no STFT exists yet (#27), so frequencies are measured with a 1 048 576-point zero-padded `numpy.fft` and a parabola through three log-magnitude bins. Zero padding interpolates the spectrum but adds no resolution. The measurement is trustworthy to a fraction of a cent here because every partial is isolated and the window is long (1.5 to 2 s).

## Common mistakes and limits

- Treating the partials as harmonics. At the 10th partial a typical high string is tens of cents away.
- Tuning plain Karplus-Strong by choosing $N = \text{round}(f_s/f_0)$. It forgets the 0.5 sample of the loss filter and the rounding, and errs by up to 15 cents on the notes of the figure.
- Using $a = (1-d)/(1+d)$ and assuming it is exact. It is exact at DC only.
- Expecting the dispersion allpass to follow $B$ at all partials. The fit is poor for large $B$ (the 659 Hz row) and it is not meant for the partials above $f_s/4$.
- Nonlinear effects are absent: no tension modulation, no coupling between strings or polarizations, no body resonance, no pick position, no beating of the two polarizations of a real string.
- Decay is a design parameter (`decay_time`), not a function of the string's gauge.
- With `strum_ms` large or `duration` short, late notes may start after the clip ends. They are in the ground truth and not in the audio.

## Further reading

Start here:

- Smith, J. O., *Physical Audio Signal Processing*, [The Karplus-Strong Algorithm](https://ccrma.stanford.edu/~jos/pasp/Karplus_Strong_Algorithm.html). One page with the block diagram.

Going deeper:

- The same book on [digital waveguides](https://ccrma.stanford.edu/~jos/pasp/Digital_Waveguide_Models.html), [first-order allpass interpolation](https://ccrma.stanford.edu/~jos/pasp/First_Order_Allpass_Interpolation.html), [Thiran allpass interpolators](https://ccrma.stanford.edu/~jos/pasp/Thiran_Allpass_Interpolators.html) and [dispersion filter design](https://ccrma.stanford.edu/~jos/pasp/Dispersion_Filter_Design.html).
- Fletcher and Rossing, [*The Physics of Musical Instruments*](https://doi.org/10.1007/978-0-387-21603-4), 2nd edition, 1998 (paywalled), ch. 2 (strings and bars) and ch. 9 (guitars and lutes).
- Laakso, Välimäki, Karjalainen and Laine, [Splitting the unit delay](https://doi.org/10.1109/79.482137), IEEE Signal Processing Magazine, 1996 (paywalled). A survey of fractional delay filters.

Original source:

- Karplus and Strong, [Digital Synthesis of Plucked-String and Drum Timbres](https://doi.org/10.2307/3680062), Computer Music Journal, 1983 (paywalled; [free copy from Karplus](https://users.soe.ucsc.edu/~karplus/papers/digitar.pdf)).
- Jaffe and Smith, [Extensions of the Karplus-Strong Plucked-String Algorithm](https://doi.org/10.2307/3680063), Computer Music Journal, 1983 (paywalled; [free copy at UC San Diego](http://musicweb.ucsd.edu/~trsmyth/papers/KSExtensions.pdf)). Tuning, dispersion and dynamics, as used here.
- Fletcher, [Normal Vibration Frequencies of a Stiff Piano String](https://doi.org/10.1121/1.1918933), JASA, 1964 (paywalled). The formula for $f_n$ with $B$.
