# 04. The DFT, the FFT and phasors

## What problem it solves in the project

Every later stage (STFT, CQT, pitch tracking) asks the same question of a short piece of signal: how much of each frequency is in it? The answer is the discrete Fourier transform (DFT). This doc explains what the DFT computes (a correlation with rotating phasors), why a fast algorithm exists (the FFT, $O(N \log N)$ instead of $O(N^2)$), and how to read its output. The core keeps calling `numpy.fft`. The two implementations in `examples/` (a matrix DFT and a recursive radix-2 FFT) are learning code only and live outside `chordp`.

## Intuition (no formulas)

Imagine a stick that spins at a fixed speed. Tie a weight to the end of it, then at each tick of the clock move the weight outward by the current signal value. Plot where the weight sits at every tick and find the average position of all the points, their center of mass.

- If the stick spins at a different speed than the signal wiggles, the points scatter around the origin in every direction and the center of mass stays at the origin.
- If the stick spins at the same speed as the signal, the wiggle always pushes the weight in the same direction relative to the stick, and the points pile up on one side. The center of mass moves away from the origin. Its distance is the amount of that frequency in the signal, and its direction is the phase.

The DFT repeats this for $N$ stick speeds and reports every center of mass. The figure below shows three of them.

## Math

### Phasors

A **phasor** is a point turning on the unit circle, $e^{i\theta} = \cos\theta + i\sin\theta$. A phasor that makes $k$ turns in $N$ samples is $e^{i 2\pi k n / N}$ at sample $n$. A real cosine is two phasors turning in opposite directions:

$$\cos\theta = \tfrac12 e^{i\theta} + \tfrac12 e^{-i\theta}$$

### The DFT

For a signal $x[0], \dots, x[N-1]$ the DFT is

$$X[k] = \sum_{n=0}^{N-1} x[n]\, e^{-i 2\pi k n / N}, \qquad k = 0, \dots, N-1.$$

This is numpy's convention (no scaling, minus sign in the exponent). $X[k]/N$ is the center of mass of the points $x[n]\,e^{-i2\pi kn/N}$: the signal multiplied by a phasor that turns $k$ times per window, backwards. Backwards, so that a component turning forwards at the same speed is brought to rest.

Why this detects frequency: for integers $k, m$,

$$\frac1N \sum_{n=0}^{N-1} e^{i 2\pi (m-k) n / N} = \begin{cases} 1 & m \equiv k \pmod N \\ 0 & \text{otherwise.} \end{cases}$$

Feed in $x[n] = a\,e^{i2\pi m n/N}$ and the center of mass is $a$ if $k = m$ and exactly 0 for every other bin. A real cosine of amplitude $A$ at bin $m$ gives two phasors of length $A/2$, one at $+m$ and one at $-m \equiv N-m$. Each shows up in its own bin as $X = AN/2$ (see [derivations](derivations.md) for the proof).

### Frequencies of the bins

With sample rate $f_s$, bin $k$ is the frequency $k f_s / N$. Bins above $N/2$ stand for negative frequencies, $k - N$. For real input, $X[N-k] = \overline{X[k]}$, so half the spectrum is redundant. `numpy.fft.rfft` returns only bins $0 \dots \lfloor N/2 \rfloor$. This is where the Nyquist limit of [chapter 03](../03-sampling-and-aliasing/README.md) shows up again.

### As a matrix

Stack the phasors as the rows of an $N\times N$ matrix $W_{kn} = e^{-i2\pi kn/N}$. Then $X = Wx$. The rows are orthogonal, $W W^H = N I$, which is the identity above.

## Physics / electronics / computing

### Cost of the matrix product

$X = Wx$ computes $N$ outputs, each a sum of $N$ products: $N^2$ complex multiplications. For a one-second clip at 44 100 Hz that is about $2\times10^9$, per transform. An STFT does one transform per frame.

### Cost of the radix-2 FFT, read from the code

`fft_radix2` in [`examples/dft_fft.py`](examples/dft_fft.py) does three things for a length $N$ (a power of two):

```python
even = fft_radix2(x[0::2])  # a DFT of length N/2
odd = fft_radix2(x[1::2])  # another DFT of length N/2
twiddle = np.exp(-2j * np.pi * np.arange(n // 2) / n) * odd  # N/2 multiplications
return np.concatenate([even + twiddle, even - twiddle])  # N additions
```

The reason this is correct is in [derivations](derivations.md): splitting the sum by parity of $n$ gives $X[k] = E[k] + e^{-i2\pi k/N} O[k]$ and $X[k+N/2] = E[k] - e^{-i2\pi k/N} O[k]$, so one half-length DFT of each parity serves two outputs.

Count the work. Call $T(N)$ the multiplications of a length-$N$ call. Reading the code:

- two recursive calls of length $N/2$: $2\,T(N/2)$;
- one line of $N/2$ twiddle multiplications;
- length 1 returns at once: $T(1) = 0$.

$$T(N) = 2\,T(N/2) + N/2.$$

Unroll it. Level 0 does $N/2$ multiplications. Level 1 has two calls of length $N/2$, each doing $N/4$: again $N/2$ in total. Every level has the same total, $N/2$, because the number of calls doubles while their size halves. Halving $N$ down to 1 takes $\log_2 N$ levels, so

$$T(N) = \frac N2 \log_2 N, \qquad \text{additions} = N \log_2 N.$$

That is $O(N\log N)$. `multiplications_radix2(n)` runs the same recursion and the tests check it equals $\tfrac N2\log_2 N$ for $N = 2, \dots, 1024$.

| $N$ | matrix, $N^2$ | radix-2, $\frac N2\log_2 N$ | ratio |
|---|---|---|---|
| 8 | 64 | 12 | 5× |
| 1024 | 1 048 576 | 5 120 | 205× |
| 65 536 | 4.3×10⁹ | 524 288 | 8192× |

The gain grows with $N$, which is why the STFT can afford a transform per frame.

### Practical notes

- Powers of two are the simplest case, not the only one. `numpy.fft` handles any length (see Further reading).
- Real input: `rfft` does about half the work and returns half the bins.
- Precision: the FFT also has smaller rounding error than the matrix product, because each output sums $O(\log N)$ stages rather than $N$ terms.
- The recursive version allocates arrays at each level and calls Python $N$ times. It is for reading, not for speed: `numpy.fft` (compiled) is far faster on the same input.

## How it translates to code

| Math | Code |
|---|---|
| $W$ | `dft_matrix(n)` |
| $X = Wx$ | `naive_dft(x)` |
| even/odd split, $e^{-i2\pi k/N}$ twiddle, butterflies | `fft_radix2(x)` |
| $T(N)$ | `multiplications_radix2(n)`, `multiplications_naive(n)` |
| $X[k]/N$ for a probe $k$ | `center` in the [notebook](notebooks/phasor_sum.py) |

- Examples: [`examples/dft_fft.py`](examples/dft_fft.py), tests in [`examples/test_dft_fft.py`](examples/test_dft_fft.py).
- Figure builder: `phasor_sum` in [`debugger/figures/dft.py`](../../../debugger/figures/dft.py).
- Notebook: [`notebooks/phasor_sum.py`](notebooks/phasor_sum.py).

Choices with alternatives:

- **The core calls `numpy.fft`.** An own FFT would be slower and give no new knowledge beyond this doc. `numpy.fft` is an allowed primitive, and the learning versions are tested against it so that they stay honest.
- **Recursive radix-2 over iterative.** The recursive form mirrors the derivation line by line. The iterative form (bit-reversal permutation, then in-place butterflies) avoids the allocations but hides the idea.
- **Power-of-two only, raising otherwise.** Padding silently with zeros would change the answer (it samples the spectrum at different frequencies). `fft_radix2` raises `ValueError` and leaves the choice to the caller. `naive_dft` accepts any length.
- **numpy's sign and scale.** Minus sign in the exponent and no $1/N$, so that the examples compare equal to `numpy.fft.fft` without conversion.

## Reproducible experiment

```bash
uv run python -m debugger.export phasor-sum            # seed 0 by default
uv run python -m debugger.export phasor-sum --seed 1   # another phase
uv run marimo edit docs/learn/04-dft-fft-and-phasors/notebooks/phasor_sum.py
uv run pytest docs/learn/04-dft-fft-and-phasors        # examples and notebook
```

The first command writes `docs/figures/04-dft-fft-and-phasors/phasor-sum.png`. It needs Chrome for Kaleido. If Chrome is missing, run `uv run plotly_get_chrome` once.

![The signal times a phasor, for probes at 1, 3 and 5 Hz](../../figures/04-dft-fft-and-phasors/phasor-sum.png)

What to observe:

- The signal is a 3 Hz cosine sampled at 64 Hz for one second. Each panel shows the points $x[n]\,e^{-i2\pi f n/f_s}$ for one probe frequency $f$, and the red cross is their center of mass.
- Probe 1 Hz and probe 5 Hz: the points trace a loop pattern around the origin and the center of mass sits on it, up to rounding error.
- Probe 3 Hz: the points all lie on one small circle. Its center is away from the origin, at distance $A/2 = 0.5$. That distance is $|X[3]|/N$.
- Change the seed: the phase changes, so the circle moves around the origin, but its distance stays 0.5.

In the notebook, move the slider. The center of mass leaves the origin at 3 Hz (amplitude 1, length 0.5) and at 7 Hz (amplitude 0.5, length 0.25), and nowhere else. The notebook's test cells check each reading against `numpy.fft.fft`.

## A/B against librosa

Not applicable: librosa's own spectral functions call `numpy.fft`, so the test against `numpy.fft` is the oracle for this doc. The STFT comparison is in [chapter 06](../06-time-frequency-uncertainty/README.md).

### The helix in the debugger

The flat figure above drops the time of each point. Keep it and the points become a helix: the signal times $e^{-i2\pi f t}$, drawn as $(t, \operatorname{Re}, \operatorname{Im})$. Seen from the end of the time axis it is the same picture as before. The red line is the center of mass held over the whole clip, parallel to the time axis, at distance $|X(f)|/N$ from it.

```bash
uv run python -m debugger.export phasor-helix            # seed 0 by default
uv run python -m debugger          # then move the "Phasor helix" slider
```

![A 110 Hz tone as a helix, probed at 160 Hz and at 110 Hz](../../figures/04-dft-fft-and-phasors/phasor-helix.png)

*A 110 Hz tone (A2, amplitude 1) as a helix. At the probe 110 Hz the tone is a partial of the clip: the red center of mass leaves the time axis, by $|X(f)|/N = A/2 = 0.5$. At 160 Hz, which is not a partial of this clip, it stays on the axis, at 0.000.*

- Probe 160 Hz: the helix is a ring around the time axis, and the red line sits on the axis.
- Probe 110 Hz (the tone's frequency): the ring stops turning around the axis and drifts to one side. The red line leaves the axis, at $A/2 = 0.5$.
- In the debugger the slider sets $f$ for the clip of the current settings. With the default C major chord, the readout $|X(f)|/N$ is about 0.0003 at 100 Hz and 0.017 at 164.8 Hz (the E3 of the chord), and it falls back to 0.001 at 170 Hz. The same happens at the other partials.
- The [feature flag](../00-how-to-use-this-repo/README.md#the-debugger-and-its-feature-flags) `show-helix=off` hides the panel.

The code is `helix` in `debugger/analysis.py` (the math, the line keeps at least `MIN_POINTS_PER_TURN` = 16 samples per turn of the probe and at most `MAX_HELIX_POINTS` points, so a fast probe draws an excerpt of the clip; the center of mass always uses every sample) and `helix_figure` in [`debugger/figures/dft.py`](../../../debugger/figures/dft.py).

## Common mistakes and limits

- **A bin is not a frequency.** Bin $k$ means $k f_s/N$ Hz. A tone between bins leaks into its neighbours ([chapter 05](../05-windows-and-spectral-leakage/README.md), on windows, explains how much).
- **Reading bins above $N/2$ as high frequencies.** They are the negative frequencies. With real input, ignore them or use `rfft`.
- **Forgetting the scale.** `fft` of a cosine of amplitude $A$ peaks at $AN/2$. Divide by $N$ (and double, for real input) to get $A$.
- **Zero padding adds no information.** It interpolates the same spectrum at more frequencies. Resolution is set by the window length, $f_s/N$.
- **Passing a non-power-of-two length to `fft_radix2`.** It raises. This is on purpose.
- **Counting multiplications is not timing.** The recursive Python version loses to `numpy.fft` at every size, even when it does fewer operations than the matrix product.

## Further reading

Start here:

- Müller, FMP Notebooks, [Discrete Fourier Transform (DFT)](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C2/C2_DFT-FFT.html). The matrix, the FFT and their running times in Python. The free companion of section 2.4 of Müller, [*Fundamentals of Music Processing*](https://doi.org/10.1007/978-3-030-69808-9), 2nd edition, 2021 (paywalled).

Going deeper:

- Smith, J. O., *Mathematics of the Discrete Fourier Transform*, [The DFT Derived](https://ccrma.stanford.edu/~jos/mdft/DFT_Derived.html). Builds the DFT from orthogonal sinusoids, one small step at a time. His [Phasor](https://ccrma.stanford.edu/~jos/mdft/Phasor.html) is only the fixed complex amplitude, while in this book a phasor is the turning point.
- Oppenheim and Schafer, [*Discrete-Time Signal Processing*](https://ocw.mit.edu/courses/res-6-dtsp-discrete-time-signal-processing/), 3rd edition (free from MIT OpenCourseWare), ch. 8 (the DFT) and ch. 9 (FFT algorithms).
- Lengths that are not powers of two:
  - **[Mixed-radix](https://ccrma.stanford.edu/~jos/mdft/Mixed_Radix_Cooley_Tukey_FFT.html)** FFT: factor $N = N_1 N_2 \cdots$ and split by each factor, not only by 2. This is the same idea as radix-2, and it is what `numpy.fft` does for lengths such as 12 or 1000.
  - **[Bluestein's algorithm](https://ccrma.stanford.edu/~jos/mdft/Bluestein_s_FFT_Algorithm.html)** (chirp-z): rewrites a DFT of any length, including primes, as a convolution that is computed with power-of-two FFTs. It keeps $O(N\log N)$ for every $N$.

Original source:

- Cooley and Tukey, [An algorithm for the machine calculation of complex Fourier series](https://doi.org/10.1090/S0025-5718-1965-0178586-1), Mathematics of Computation, 1965. Five pages that made the FFT known.
