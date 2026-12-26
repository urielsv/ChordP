# 03. Sampling and aliasing

## What problem it solves in the project

Every later step (STFT, CQT, pitch tracking) works on a list of numbers, not on a sound wave. This doc explains what is lost when a wave becomes that list, and gives the first tools of the **Synthetic bench**: sines and sums of sines at an explicit sample rate, and a WAV writer to listen to them. The main lesson is that a frequency above half the sample rate does not disappear. It shows up as a different, lower frequency, and nothing in the samples says it was fake.

## Intuition (no formulas)

Film a spinning wheel at 24 frames per second. When the wheel turns almost one full turn between frames, it looks like it turns slowly, maybe backwards. The camera only sees the wheel at instants, and several real speeds produce the same pictures.

Sampling a sound does the same. The microphone voltage is continuous. The converter reads it `sr` times per second. A tone that wiggles faster than the converter can follow produces the same readings as a slower tone, so after sampling the two cannot be told apart.

## Math

A continuous tone, sampled at $t_n = n / f_s$ with sample rate $f_s$:

$$x[n] = A \sin(2\pi f \, n / f_s + \varphi)$$

Add an integer $k$ to the frequency in multiples of $f_s$:

$$\sin\!\big(2\pi (f + k f_s)\, n / f_s + \varphi\big) = \sin\!\big(2\pi f n / f_s + 2\pi k n + \varphi\big) = x[n]$$

because $2\pi k n$ is a multiple of $2\pi$ for integer $n$. So $f$, $f \pm f_s$, $f \pm 2 f_s$, ... give identical samples. We pick the representative closest to zero:

$$f_\text{alias} = f - f_s \cdot \operatorname{round}(f / f_s) \in [-f_s/2,\ f_s/2]$$

The limit $f_N = f_s / 2$ is the **Nyquist frequency**. A tone below it is its own representative. A tone above it folds. A spectrum shows $|f_\text{alias}|$. The sign says the phasor turns backwards (the wheel looks like it runs in reverse); the samples are the same as those of a sine at $f_\text{alias}$ with the same phase.

Example used in the figure: $f_s = 10$ Hz, $f = 8$ Hz gives $f_\text{alias} = 8 - 10 = -2$ Hz, shown as 2 Hz.

The Nyquist–Shannon theorem is the other half: a signal that has no content at or above $f_N$ is described completely by its samples. Aliasing is what happens when that condition fails.

## Physics / electronics / computing

- **ADC.** A real converter is preceded by an analog low-pass filter (the anti-aliasing filter) that removes content above $f_N$ before sampling. After sampling, nothing can undo aliasing, so the filter has to come first.
- **Why 44 100 Hz.** Human hearing reaches about 20 kHz. $f_s = 44\,100$ Hz puts $f_N = 22\,050$ Hz above it and leaves room for a filter that is not perfectly sharp. The synth in this repo defaults to that rate.
- **Guitar.** The open low E is 82.4 Hz, but its partials reach well past 10 kHz, and the pick noise goes further. At 44 100 Hz everything audible is below $f_N$. The same reasoning applies if you resample to a lower rate for speed: filter first, or the high partials fold onto notes that were never played.
- **Float64.** Samples are `float64` in the core. 16 bit appears only at the WAV boundary, where each sample is rounded to one of 65 536 levels (an error of at most half a level, $1/65536$ of full scale).

## How it translates to code

| Math | Code |
|---|---|
| $f_s$ | `sr` (always an explicit argument) |
| $A$, $f$, $\varphi$ | `amplitude`, `freq`, `phase` in `sine` |
| $N = f_s \cdot \text{duration}$ | `num_samples(sr, duration)` |
| $f_\text{alias}$ | `alias_frequency(freq, sr)` |
| sum of tones | `sum_of_sines(freqs, amplitudes, sr=..., duration=...)` |

- Signal generators: `src/chordp/synth/signals.py`.
- WAV writer: `src/chordp/synth/wav.py` (stdlib `wave`, mono 16-bit PCM, writing only).
- Figure builder: `aliasing_fold` in [`debugger/figures/sampling.py`](../../../debugger/figures/sampling.py). It lives outside `chordp` because it imports plotly.

Choices with alternatives:

- **`sr` as an argument, never a global.** A global default (44 100) would hide the one number this doc is about. Every function states its rate, so a test can set `sr=10` and see aliasing at human scale.
- **Sample count.** `round(sr * duration)` instead of truncating. Truncating loses a sample whenever the product is $0.9999\ldots$ in floating point.
- **Signed alias.** `alias_frequency` returns a value in $[-f_s/2, f_s/2]$ instead of its absolute value. The sign keeps the identity "same samples as a sine at that frequency" exact, which the tests rely on. Take `abs` when you want what a spectrum shows.
- **WAV scaling.** Samples are multiplied by 32768 and rounded, so $-1.0$ maps to $-32768$ and $+1.0$ saturates at $32767$. Multiplying by 32767 would make the encoder symmetric but disagree with the usual decoder (divide by 32768). Samples outside $[-1, 1]$ raise an error: clipping silently hides a bug upstream.
- **Rounding versus dither.** The writer rounds to the nearest level and adds no dither. Dither hides quantization distortion on quiet material; here a clean, deterministic file matters more.

## Reproducible experiment

```bash
uv run python -m debugger.export aliasing-fold            # seed 0 by default
uv run python -m debugger.export aliasing-fold --seed 1   # another phase
```

The command writes `docs/figures/03-sampling-and-aliasing/aliasing-fold.png` at 2× scale. It needs Chrome for Kaleido. If Chrome is missing, run `uv run plotly_get_chrome` once.

![An 8 Hz tone sampled at 10 Hz and its 2 Hz alias](../../figures/03-sampling-and-aliasing/aliasing-fold.png)

What to observe:

- Left: the solid curve is the 8 Hz tone, the dots are its samples at 10 Hz, and the dashed curve is a 2 Hz sine. The dashed curve passes through every dot. The samples cannot tell the two apart.
- Right: apparent frequency against true frequency. Up to Nyquist (5 Hz) the line is the identity. Past it the line folds back down, reaches 0 at 10 Hz, and goes up again. The orange dot is the tone in the left panel: 8 Hz appears as 2 Hz.
- Change the seed: the phase changes, the dots move, the dashed curve still goes through them.

To listen, write a tone to a file (WAV files are gitignored):

```python
from chordp.synth.signals import sine
from chordp.synth.wav import write_wav

sr = 8000
write_wav("alias.wav", sine(5000.0, sr=sr, duration=1.0, amplitude=0.5), sr=sr)  # plays as 3000 Hz
```

## Common mistakes and limits

- Treating $f_s / 2$ as a safe frequency. At exactly $f_N$ a sine's samples depend on its phase (a cosine alternates $\pm 1$, a sine is all zeros). Stay clearly below it.
- Checking frequencies in a spectrum without knowing the sample rate. The same bin index means a different frequency at another `sr`.
- Expecting resampling to be free: halving the rate without a low-pass filter folds the upper half of the spectrum onto the lower half.
- Floating-point error grows with $f \cdot n$: for very large frequencies or long signals the phase $2\pi f n / f_s$ loses precision. Tests that compare a tone to its alias use a tolerance of 1e-8 for this reason.
- This doc covers uniform sampling of a pure tone. Jitter, non-uniform sampling and the real shape of an anti-aliasing filter are out of scope.

## Further reading

Start here:

- Müller, FMP Notebooks, [Digital Signals: Sampling](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C2/C2S2_DigitalSignalSampling.html). The same ideas as this chapter with other examples and runnable Python. The free companion of section 2.2.2 of Müller, [*Fundamentals of Music Processing*](https://doi.org/10.1007/978-3-030-69808-9), 2nd edition, 2021 (paywalled).

Going deeper:

- Smith, J. O., *Mathematics of the Discrete Fourier Transform*, [Aliasing of Sampled Signals](https://ccrma.stanford.edu/~jos/mdft/Aliasing_Sampled_Signals.html). Derives the full spectrum of a sampled signal, not only of one tone.
- Oppenheim and Schafer, [*Discrete-Time Signal Processing*](https://ocw.mit.edu/courses/res-6-dtsp-discrete-time-signal-processing/), 3rd edition (free from MIT OpenCourseWare), ch. 4. Sampling, reconstruction and changing the sample rate, in full.

Original source:

- Shannon, [Communication in the Presence of Noise](https://doi.org/10.1109/JRPROC.1949.232969), Proc. IRE, 1949 (paywalled; [free scan at MIT](https://fab.cba.mit.edu/classes/S62.12/docs/Shannon_noise.pdf)). Theorem 1 is the sampling theorem.
