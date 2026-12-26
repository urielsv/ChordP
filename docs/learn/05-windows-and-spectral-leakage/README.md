# 05. Windows and spectral leakage

## What problem it solves in the project

The STFT cuts a recording into short frames and takes an FFT of each one. Cutting a frame is the same as multiplying the signal by a rectangle that is 1 inside the frame and 0 outside. That rectangle changes the spectrum: a pure tone no longer shows up as a single line but spreads over neighbouring bins. This is **Spectral leakage**. For a guitar chord it matters because a strong low note leaks into the bins of a weak high note and can hide it. This doc gives the four **Analysis windows** the STFT ([chapter 06](../06-time-frequency-uncertainty/README.md)) chooses from, and explains what each one trades.

## Intuition (no formulas)

An FFT assumes the frame repeats forever. If the frame holds a whole number of cycles of a tone, the repeated copies join smoothly and the spectrum is one clean line. If it does not, the copies meet with a jump, and a jump contains every frequency. That jump is the leakage.

A window fades the frame in and out so the jump disappears. The price is that the tone is no longer a razor-thin line: the fade smears it a little. So every window picks a point on one trade-off:

- a narrow **Main lobe** separates two close notes, but leaks far away;
- a low **Side lobe** keeps a loud note from hiding a quiet one, but the main lobe is wide.

## Math

A frame of $N$ samples multiplied by a window $w[k]$. Multiplication in time is convolution in frequency, so the spectrum of the frame is the true spectrum convolved with $W(f)$, the spectrum of the window. A tone becomes a copy of $W$ centred on the tone's frequency.

The rectangular window is $w[k] = 1$. Its spectrum is a Dirichlet kernel, which behaves like $\sin(\pi N f) / (\pi f)$: a main lobe of null-to-null width 2 bins, then side lobes that fall off slowly, the first one only 13.3 dB below the peak.

Hann, Hamming and Blackman are sums of cosines:

$$w[k] = a_0 - a_1 \cos\!\frac{2\pi k}{M} + a_2 \cos\!\frac{4\pi k}{M}, \qquad k = 0,\dots,N-1$$

| Window | $a_0$ | $a_1$ | $a_2$ |
|---|---|---|---|
| Hann | 0.5 | 0.5 | 0 |
| Hamming | 0.54 | 0.46 | 0 |
| Blackman | 0.42 | 0.5 | 0.08 |

**Periodic against symmetric** is the choice of $M$:

- Symmetric: $M = N - 1$. The first and last samples are mirror images, so $w[k] = w[N-1-k]$. This is the form for filter design.
- Periodic: $M = N$. The window is one full period of the cosine sampled $N$ times, so it equals the first $N$ samples of the symmetric window of length $N+1$. This is the form for spectral analysis, because the frame it multiplies is treated as one period by the FFT.

Measured at $N = 256$ with a zero-padded FFT (64 times):

| Window | Highest side lobe | Main lobe (null to null) | Coherent gain $\sum w / N$ |
|---|---|---|---|
| Rectangular | −13.3 dB | 2 bins | 1.00 |
| Hann | −31.5 dB | 4 bins | 0.50 |
| Hamming | −42.7 dB | 4 bins | 0.54 |
| Blackman | −58.1 dB | 6 bins | 0.42 |

Each step down in side-lobe height costs main-lobe width. Hamming has the same width as Hann with a lower first side lobe, because its coefficients are chosen to cancel that lobe. The price is that its far side lobes fall off slowly (about 6 dB per octave against 18 for Hann), as the figure shows.

The coherent gain is the peak height of a unit sine after windowing, relative to the rectangular window. Divide by it when you need true amplitudes.

## Physics / electronics / computing

- **Real tones are never on a bin.** A bin is $f_s / N$ wide (at 44 100 Hz and $N = 4096$, 10.8 Hz). A guitar note falls anywhere between bins, so leakage is the normal case.
- **Dynamic range.** A guitar's low E fundamental can be 40 dB or more above a high partial of another string. With a rectangular window the leakage of a tone 10 bins away is only about −26 dB (see the figure below), which buries the quiet one. Hann pushes it to about −67 dB.
- **Resolution.** Two tones are separate only if they are further apart than about the main-lobe half-width. At $N = 4096$ and 44 100 Hz Hann resolves tones about $2 \times 10.8 = 21.5$ Hz apart. Neighbouring guitar semitones around E2 (82 Hz) are 5 Hz apart, so no window at that length separates them. Longer frames, or the CQT, are needed.
- **Cost.** Building a window is $O(N)$ and happens once per STFT. Multiplying each frame is $N$ multiplications.
- **Float64.** Windows are `float64`, like every signal in the core.

## How it translates to code

| Math | Code |
|---|---|
| $N$ | `n` |
| periodic ($M = N$) or symmetric ($M = N-1$) | `periodic=True` (default) or `False` |
| $a_0, a_1, a_2$ | the arguments of `_cosine_sum` in `src/chordp/dsp/windows.py` |
| $w[k]$ | `hann(n)`, `hamming(n)`, `blackman(n)`, `rectangular(n)` |
| window chosen by a config value | `get_window(name, n)`, with `name: WindowName` |

- Windows: `src/chordp/dsp/windows.py`.
- Figure builders: `window_shapes_and_spectra`, `periodic_vs_symmetric` and `off_bin_leakage` in [`debugger/figures/windows.py`](../../../debugger/figures/windows.py).
- Tests: `tests/test_windows.py` checks closed-form values, symmetry, the periodic/symmetric relation, and measures side-lobe height and main-lobe width with a zero-padded `numpy.fft`.

Choices with alternatives:

- **Periodic by default.** Matches librosa (`fftbins=True`) and `scipy.signal.get_window`. A symmetric window used in an STFT is slightly too short for its period and leaks a little more.
- **One implementation for three windows.** They share the generalized-cosine form, so one private function and three coefficient sets keep the formulas visible side by side.
- **Hamming 0.54, not 25/46.** The common 0.54/0.46 pair is what librosa and scipy use. The exact equiripple value $25/46 \approx 0.5435$ cancels the first side lobe more fully but would not match the oracle.
- **A `Literal` of names.** `WindowName` lets pyright reject a misspelt window in a config, and `WINDOW_NAMES` lists them for validation.
- **No Kaiser.** It has a tunable trade-off ($\beta$) and needs a Bessel function. It can be added later if a tunable trade-off turns out to be useful.
- **Length 0 and 1.** Length 0 gives an empty array and length 1 gives `[1.0]`, as in scipy.

## Reproducible experiment

```bash
uv run python -m debugger.export window-shapes-and-spectra
uv run python -m debugger.export periodic-vs-symmetric
uv run python -m debugger.export off-bin-leakage            # seed 0 by default
uv run python -m debugger.export off-bin-leakage --seed 1   # another phase
```

The commands write PNGs at 2× scale to `docs/figures/05-windows-and-spectral-leakage/`. They need Chrome for Kaleido. If Chrome is missing, run `uv run plotly_get_chrome` once.

![Four windows and their spectra](../../figures/05-windows-and-spectral-leakage/window-shapes-and-spectra.png)

What to observe:

- Left: the rectangular window is flat. Hann and Blackman go to zero at the start. Hamming stops at 0.08.
- Right: the rectangular spectrum has the narrowest main lobe, nulls at ±1 bin, and side lobes that stay high. Blackman has the widest main lobe (nulls at 3 bins) and the lowest side lobes. Hann and Hamming sit between: same width, Hamming with a lower first side lobe and Hann with side lobes that fall away faster.

![A sine on a bin and half a bin off, with and without a window](../../figures/05-windows-and-spectral-leakage/off-bin-leakage.png)

- Left: a 20 Hz sine in 256 samples at 256 Hz has exactly 20 cycles. The rectangular window shows a single bin. Hann shows three (the peak and two bins 6 dB down), and everything else is at the floor.
- Right: the same sine at 20.5 Hz. The rectangular window leaks across the whole spectrum, still only about −32 dB at bin 40, 20 bins from the tone. Hann is below −80 dB there. This is the case that every real note is in.
- Change the seed: the phase changes. The peak heights shift slightly, the leakage pattern stays.

![Periodic and symmetric Hann of the same length](../../figures/05-windows-and-spectral-leakage/periodic-vs-symmetric.png)

- The dotted curve is one full period of the Hann cosine. The periodic window samples it at $k = 0 .. 15$, so it reaches 1 at $k = 8$ and would reach 0 at $k = 16$. The symmetric window squeezes the same shape into 15 steps, so it ends at 0 at $k = 15$ and its samples drift off the curve.

## A/B against librosa (if applicable)

Not done in this feat: librosa is not yet in the dev group on this branch. When it is, the check is one line per window against `librosa.filters.get_window(name, n, fftbins=periodic)`, with `boxcar` as the rectangular name, and a tolerance of 1e-12 (same closed form, only `cos` rounding differs).

## Common mistakes and limits

- Using a symmetric window (`np.hanning`) for an STFT. It is a different, slightly leakier window than the periodic one librosa uses.
- Comparing amplitudes across windows without dividing by the coherent gain.
- Reading the side-lobe level off a spectrum that is not zero-padded. With 1 sample per bin the FFT may hit a null and miss the lobe. The tests pad 64 times for this reason.
- Believing a window removes leakage. It lowers it away from the tone and widens it near the tone.
- Textbook side-lobe values are for large $N$ (Harris 1978). At small $N$ the measured values move by a few tenths of a dB. The tests use $N = 256$ and a tolerance of 0.5 dB.
- This doc covers the fixed windows and a single frame. Overlap, hop size and window normalization in the STFT are in [chapter 06](../06-time-frequency-uncertainty/README.md).

## Further reading

Start here:

- Müller, FMP Notebooks, [STFT: Influence of Window Function](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C2/C2_STFT-Window.html). The effect of the window's shape and length on real sounds. The free companion of section 2.5 of Müller, [*Fundamentals of Music Processing*](https://doi.org/10.1007/978-3-030-69808-9), 2nd edition, 2021 (paywalled).

Going deeper:

- Smith, J. O., *Spectral Audio Signal Processing*, [Spectrum Analysis Windows](https://ccrma.stanford.edu/~jos/sasp/Spectrum_Analysis_Windows.html). Derives the spectrum of each window here and of many more.
- Oppenheim and Schafer, [*Discrete-Time Signal Processing*](https://ocw.mit.edu/courses/res-6-dtsp-discrete-time-signal-processing/), 3rd edition (free from MIT OpenCourseWare), ch. 10. Fourier analysis of signals using the DFT.

Original source:

- Harris, [On the use of windows for harmonic analysis with the discrete Fourier transform](https://doi.org/10.1109/PROC.1978.10837), Proc. IEEE, 1978 (paywalled; [free scan at MIT](https://web.mit.edu/xiphmont/Public/windows.pdf)). The table of windows that everyone quotes.
