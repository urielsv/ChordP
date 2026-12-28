# 06. Time-frequency uncertainty

## What problem it solves in the project

A guitar chord changes over time: the pick attack lasts a few milliseconds, the strings ring for seconds, and a strum spreads the six onsets over 50 ms or more. One FFT of the whole clip says which frequencies are present but not when. The **STFT** answers both questions at once by cutting the clip into short, overlapping **Frames**, windowing each one ([chapter 05](../05-windows-and-spectral-leakage/README.md)) and taking an FFT of each one ([chapter 04](../04-dft-fft-and-phasors/README.md)). The result is a grid of complex numbers, frequency by time.

This doc builds that grid, explains the framing choices (**Hop**, overlap, **Center padding**), and shows the price: a longer frame separates close notes better and locates events worse. Every later stage (CQT, onsets, chroma) starts from this trade-off.

It also introduces the first **Stage** Protocol of the core. The STFT is defined as an interface, ours and librosa's both satisfy it, and one test compares them ([ADR 0002](../../adr/0002-stages-are-protocols-injected-by-the-caller.md)).

## Intuition (no formulas)

Think of a slide projector moving along a long film strip. Each slide shows a short piece of the strip, and you analyse each slide separately. A wide slide shows a lot of the strip at once, so slow patterns are easy to tell apart, but you can only say that something happened "somewhere on this slide". A narrow slide pins down when something happened, but a pattern that repeats slowly does not fit on it, so close frequencies blur together.

You cannot have both. A frame of $T$ seconds can tell two tones apart only if they are further apart than about $1/T$ Hz, and it can place an event in time only to within about $T$ seconds. Halving one doubles the other.

## Math

### The transform

For a signal $y$, a window $w$ of length $N$ (`n_fft`) and a hop $H$, frame $m$ and bin $k$ give

$$X[k, m] = \sum_{n=0}^{N-1} w[n]\, y[mH + n - P]\, e^{-i 2\pi k n / N}, \qquad k = 0, \dots, \lfloor N/2 \rfloor$$

where $P = \lfloor N/2 \rfloor$ if `center=True` and $P = 0$ otherwise, and $y$ is zero outside its samples. It is one DFT per frame, kept only for $k \le N/2$ because the input is real and the other half is the complex conjugate.

- **Shape.** $(1 + \lfloor N/2 \rfloor) \times M$ with $M = 1 + \lfloor (L + 2P - N)/H \rfloor$ frames for a signal of $L$ samples.
- **No normalization.** There is no $1/N$ or $1/\sqrt{N}$. A sine of amplitude $A$ at a bin centre, seen through a window with coherent gain $g = \sum w / N$, has magnitude $A N g / 2$ at its bin.
- **Frequency of bin $k$:** $k f_s / N$. **Time of frame $m$:** $mH / f_s$ with `center=True` (the frame is centred on that sample), $(mH + N/2) / f_s$ for its centre with `center=False`.

### Hop and overlap

Frames overlap by $N - H$ samples. The default $H = N/4$ is a 75 % overlap. Overlap matters because a window is small at its edges, so a sound at the edge of a frame is nearly ignored by it. Overlap makes sure every sample is near the centre of some frame. For Hann, the shifted copies add up to a constant when $H = N/2$ (the sum is 1) or $H = N/4$ (the sum is 2), and not when $H = N$ (right panel of the first figure). A constant sum means every part of the signal gets equal weight. Turning an STFT back into samples does not require it: the inverse of [chapter 10](../10-median-filters-and-hpss/README.md) divides by the sum of the squared windows, whatever its shape.

### `center` padding

With `center=False`, frame 0 starts at sample 0, so the first $N/2$ samples are only seen under the rising half of the window, and the last partial frame is dropped. With `center=True`, $N/2$ zeros are added on each side, so frame $m$ is centred on sample $mH$ and the first frame is centred on sample 0. This is what makes the time axis simple (`t = m * hop / sr`) and is librosa's default. The zeros add a small artefact at both ends: the first and last frames contain a signal that jumps from zero.

### The trade-off

Under a window of length $N$ samples (duration $T = N / f_s$):

- Bins are $f_s / N = 1/T$ Hz apart.
- A tone has a main lobe (chapter 05) of 4 bins for Hann, so two tones closer than about $4/T$ Hz merge into one hump.
- An event shorter than $T$ is spread over every frame that contains any of it, so it looks about $T$ long.

Frequency resolution times time resolution is a constant of order 1, whatever $N$ is. This is the discrete cousin of Heisenberg's uncertainty principle: a signal cannot be short in time and narrow in frequency at once. Among all windows, a Gaussian reaches the lowest possible product (Gabor, 1946).

## Physics / electronics / computing

Numbers for a guitar at $f_s = 44\,100$ Hz:

| `n_fft` | Frame | Bin width | Hann resolves tones about this far apart (4 bins) | Hop at $N/4$ |
|---|---|---|---|---|
| 512 | 11.6 ms | 86 Hz | 345 Hz | 2.9 ms |
| 2048 | 46.4 ms | 21.5 Hz | 86 Hz | 11.6 ms |
| 8192 | 186 ms | 5.4 Hz | 21.5 Hz | 46.4 ms |

- Open low E is at 82.4 Hz and F is at 87.3 Hz, 5 Hz apart. Even `n_fft = 8192` cannot separate them with a Hann window. Low strings need a longer frame or a different transform (the CQT, which uses longer frames at low frequencies).
- A strum with 20 ms between strings needs frames well under 20 ms to see the strings arrive one by one, which at 44 100 Hz means `n_fft = 512` and a blurry low end.
- **Cost.** One rfft per frame: $O(M \cdot N \log N)$ in total, and for a fixed hop it grows with $N$. Memory is $M \times (N/2 + 1)$ complex numbers, 16 bytes each in float64. A 5 s clip at 44 100 Hz with `n_fft = 2048` is $1 + (220\,500 + 2048 - 2048) / 512 = 431$ frames by 1025 bins, about 7 MB.
- **Float64.** The core is float64 throughout. librosa returns complex64 for float32 input, so the adapter in `reference/` passes `dtype=np.complex128`.

## How it translates to code

| Math | Code |
|---|---|
| $N$ | `config.n_fft` |
| $H$ | `config.hop` (`config.hop_length`, or `n_fft // 4` when it is `None`) |
| $w[n]$ | `get_window(config.window, n_fft)`, periodic |
| $P$ | `n_fft // 2` if `config.center` else 0 |
| frame $m$ | row `m` of `sliding_window_view(x, n_fft)[::hop]` |
| $X[k, m]$ | `np.fft.rfft(frames * window, axis=1).T`, shape `(1 + n_fft // 2, n_frames)` |

- Config, Protocol and our implementation: [`src/chordp/dsp/stft.py`](../../../src/chordp/dsp/stft.py).
- librosa adapter: [`reference/librosa_stft.py`](../../../reference/librosa_stft.py).
- Tests: [`tests/test_stft.py`](../../../tests/test_stft.py). Examples: [`examples/ab_difference.py`](examples/ab_difference.py), tested in [`examples/test_ab_difference.py`](examples/test_ab_difference.py).
- Figure builders: `stft_framing`, `time_frequency_tradeoff`, `stft_ab` and `stft_waterfall` in [`debugger/figures/stft.py`](../../../debugger/figures/stft.py).
- Waterfall sync: `time_range_patch` in [`debugger/sync.py`](../../../debugger/sync.py) and each panel's `graphs_3d` in [`debugger/panels/`](../../../debugger/panels/stft.py); the cap `MAX_WATERFALL_CELLS` in [`debugger/analysis.py`](../../../debugger/analysis.py). Tests: [`tests/test_debugger_sync.py`](../../../tests/test_debugger_sync.py).

Choices with alternatives:

- **A Protocol, not a function.** `Stft` has one method, `__call__(y, sr, config)`. A plain function and a class with `__call__` both satisfy it, and pyright checks the shape and types. The core never imports an implementation, so the A/B test and the debugger can pass either one ([ADR 0002](../../adr/0002-stages-are-protocols-injected-by-the-caller.md)).
- **One frozen config.** Every implementation gets the same `StftConfig`, so a difference in the output cannot come from different settings. `hop_length=None` keeps "the default" distinct from "explicitly `n_fft // 4`" and `hop` resolves it in one place.
- **`sr` is in the signature but unused.** Bins are indexed, not in Hz. Keeping it makes every stage take the sample rate explicitly, as the project convention says.
- **Strided frames, not a Python loop.** `sliding_window_view` gives all frames as a view and one `rfft` call transforms them. A loop over frames would be easier to read and slower, with the same result. Readability is kept by this being five lines.
- **Zero padding on `center`.** librosa 1.1 defaults to `pad_mode="constant"`. Older librosa versions reflected the edges instead, which avoids the jump but is not a zero-padded transform of the signal. We use zeros, and the adapter sets `pad_mode="constant"` explicitly.
- **The inverse** is its own stage, explained with HPSS in [chapter 10](../10-median-filters-and-hpss/README.md).
- **Odd `n_fft`.** Allowed. There is no Nyquist bin then, and `n_fft // 2` zeros per side is one fewer than half a frame, as in librosa.

## Reproducible experiment

```bash
uv run python -m debugger.export stft-framing                      # seed 0 by default
uv run python -m debugger.export time-frequency-tradeoff           # seed 0
uv run python -m debugger.export time-frequency-tradeoff --seed 1  # another noise floor
uv run python -m debugger.export stft-ab                           # A/B figure, seed 0
uv run python -m debugger.export stft-waterfall                    # 3D waterfall, seed 0
uv run python docs/learn/06-time-frequency-uncertainty/examples/ab_difference.py
uv run python -m debugger                                          # the same A/B view, live
# http://127.0.0.1:8050/?stft-waterfall=librosa                    # a view with the other STFT
```

The `debugger.export` commands write PNGs at 2× scale to `docs/figures/06-time-frequency-uncertainty/`. They need Chrome for Kaleido. If Chrome is missing, run `uv run plotly_get_chrome` once.

![Frame positions with and without center, and the sum of Hann windows](../../figures/06-time-frequency-uncertainty/stft-framing.png)

- Left: a 1024-sample signal (gray), `n_fft = 256`, `hop = 64`. Without `center`, frame 0 starts at sample 0 and there are 13 frames.
- Middle: with `center`, frame 0 starts 128 samples before the signal, so the first and last frames hang over the zero padding. That gives 17 frames and puts frame $m$'s centre on sample $64m$.
- Right: the sum of Hann windows at three hops. At $H = N/2$ and $N/4$ the sum is flat (1 and 2) except for the ramp at the ends. At $H = N$ it drops to zero between frames, so the samples at a frame boundary are not seen by any frame.

![The same clip with three frame lengths](../../figures/06-time-frequency-uncertainty/time-frequency-tradeoff.png)

The clip comes from `chordp.synth.signals`: two sines at 220 Hz and 233.08 Hz (A3 and A#3, 13 Hz apart) for 1 s, a 10 ms burst of 2 kHz at 0.5 s, and a quiet seeded noise floor, at $f_s = 8000$ Hz. The bottom row is one frame at 0.25 s, where only the two tones sound.

- **`n_fft = 256` (32 ms).** The burst is a short vertical line, narrow in time, but the two tones are one hump: the bin width is 31 Hz, so a 13 Hz gap cannot be seen.
- **`n_fft = 1024` (128 ms).** The burst is now about 130 ms wide, and the tones show two peaks with a dip of only about 5 dB between them. They are at the limit: the Hann main lobe is 31 Hz wide and the tones are 13 Hz apart.
- **`n_fft = 4096` (512 ms).** The tones are two clean peaks with a 40 dB valley. The burst is smeared over about half a second, nearly the whole width of a frame, and it is weaker (the same energy is spread over more frames).
- The vertical bands at the left and right edges are the zero padding of `center=True`.
- Change the seed: only the noise floor changes. The structure does not.

![The default chord's STFT as a 3D waterfall](../../figures/06-time-frequency-uncertainty/stft-waterfall.png)

The waterfall draws the same STFT magnitude as a surface: time (s) on one axis, frequency (Hz) on another, and magnitude in dB as the height. It shows the default chord (C major, additive synth, seed 0) at $n_\text{fft} = 2048$, Hann, from 0 to 2 kHz. Time runs left to right, as in the waveform and spectrogram. The frequency axis is reversed so that the high frequencies are in front and the tall low partials are at the back.

- Each partial of each string is a ridge that runs along the time axis and slopes down as the string decays. Higher partials decay faster, so their ridges fall off sooner.
- Some ridges are wavy. Two partials from different strings closer than the main lobe (about 4 bins, 43 Hz here) share one ridge, and their sum beats at the difference of their frequencies. A heatmap shows the same thing as faint stripes, but the height makes it easier to see.
- The steps near $t = 0$ are the strum: the strings start 20 ms apart, low string first.
- Heights are clipped at $-90$ dB, the bottom of the spectrogram's colour scale, so the noise floor is a flat plane.

**Why a surface and not a stack of lines.** A classic waterfall is a stack of spectra, one line per frame (`scatter3d`). A Plotly `go.Surface` draws the same grid as one mesh, so it reads as a landscape whose ridges are easy to follow over time, and the dB colour scale matches the spectrogram. A stack of lines makes each frame easy to pick out but hides the ridges behind each other once there are more than a few dozen frames. The surface is one WebGL trace; one line per frame would be 87 traces at the default config.

**Downsampling.** The surface is max-pooled (as the spectrogram is, so a narrow peak is not averaged away) until it has at most `MAX_WATERFALL_CELLS = 20 000` cells, ten times fewer than the 2D heatmap's cap, because a surface costs more per cell to draw and rotate. At the default config the surface is 186 bins below 2 kHz by 87 frames, 16 182 cells, so nothing is pooled. A finer hop or a longer clip goes over the cap and gets pooled. The band stops at 2 kHz to keep it that way: up to 6 kHz would be 558 by 87 cells, pooled to 186 rows of 3 bins (32 Hz), and close partials would start to merge. 2 kHz is also about where the chord's partials fade into the floor.

**In the debugger.** The waterfall sits under the A/B view and follows the time range of the waveform and spectrogram. Zoom either one and the waterfall's time axis takes the same range; double-click to reset and it goes back to the whole clip. The sync is one callback in `debugger/app.py` that applies `time_range_patch` from `debugger/sync.py` to every 3D graph that a panel lists in `graphs_3d`. `time_range_patch` returns a Dash `Patch` that changes only the scene's time axis, so the surface is not sent again and the camera stays where you left it.

**Feature flags of the STFT.** The [general rules](../00-how-to-use-this-repo/README.md#the-debugger-and-its-feature-flags) are in chapter 00.

| URL key | What it sets | Values (default first) |
|---|---|---|
| `show-clip`, `show-ab`, `show-waterfall` | Whether the panel is shown | `on`, `off` |
| `stft-clip` | STFT of the spectrogram | `ours`, `librosa` |
| `stft-ab-a`, `stft-ab-b` | The two STFTs of the A/B view | A: `ours`, `librosa`. B: `librosa`, `ours` |
| `stft-waterfall` | STFT of the waterfall | `ours`, `librosa` |

Setting A and B to the same name gives an error of exactly zero.

## A/B against librosa (if applicable)

Our STFT and `librosa.stft` agree to the last few bits. `tests/test_stft.py` runs the same comparison for every oracle in its `ORACLES` dict, for all four windows, `center` on and off, and several `n_fft` and hop values including a non-power-of-two (1000), an odd one (999) and a hop of 1. The tolerance is

$$\frac{\max |X_\text{ours} - X_\text{librosa}|}{\max |X_\text{librosa}|} < 10^{-10}.$$

Measured on a 2 s chord plus noise at 22 050 Hz (numpy 2.5.5, scipy 1.18.1, librosa 1.1.0, `examples/ab_difference.py`):

| `n_fft` | rectangular | hann | hamming | blackman |
|---|---|---|---|---|
| 256 | 4.0e-16 | 3.9e-16 | 3.9e-16 | 2.3e-16 |
| 512 | 2.9e-16 | 2.7e-16 | 3.3e-16 | 3.9e-16 |
| 1024 | 2.2e-16 | 2.5e-16 | 3.1e-16 | 2.8e-16 |
| 2048 | 2.3e-16 | 2.3e-16 | 4.2e-16 | 3.0e-16 |
| 4096 | 3.1e-16 | 2.8e-16 | 2.4e-16 | 3.2e-16 |

![Our STFT, librosa's and their difference in dB](../../figures/06-time-frequency-uncertainty/stft-ab.png)

The figure is the A/B view of the debugger (`uv run python -m debugger`, section "STFT A/B"). It shows the default chord (C major, additive synth, seed 0) at $n_\text{fft} = 2048$, Hann, in three panels on one time axis. All values are in dB relative to the largest magnitude of the oracle's STFT. The first two panels look the same. The third is $20 \log_{10} |X_\text{ours} - X_\text{librosa}|$ with its own colour scale: it runs from $-400$ dB to about $-320$ dB, which is the rounding noise of float64. The difference is largest where the signal is loudest (low frequencies, first 0.3 s), because rounding error scales with the value being rounded. The debugger also prints the max error, the RMS error and the correlation of the magnitudes, and any two `Stft` implementations can be put in the two slots ([ADR 0002](../../adr/0002-stages-are-protocols-injected-by-the-caller.md)).

Machine epsilon for float64 is $2.2 \times 10^{-16}$, so the largest difference is about 2 eps, relative to the largest value in the array. At the default config the largest absolute difference is $1.2 \times 10^{-13}$ against a peak magnitude of 501. Only about 0.5 % of the entries are bit-identical. The frames, the padding and the shape match exactly; what differs is the rounding.

**Cause.** librosa computes its FFT with `scipy.fft`, and we use `numpy.fft`. Both are pocketfft, but they are separate builds, and a different order of additions or different twiddle factors changes the last bit of the result. Measured on the very same windowed frames, `numpy.fft.rfft` against `scipy.fft.rfft` differs by $2.3 \times 10^{-16}$. The windows add a second source: ours and scipy's differ by at most $2.2 \times 10^{-16}$ (one ulp at 1.0; rectangular is identical), because the two compute the cosine sum in a different order. Each source alone is about 1 eps and together they stay at 1 to 2 eps. Which operation inside pocketfft changes the last bit was not traced.

**Why $10^{-10}$ and not $10^{-15}$.** The measured difference is rounding, so it depends on the library versions and the CPU's vector instructions. A tolerance 5 orders above what we see survives an upgrade of numpy, scipy or librosa and still catches every real mistake: a wrong window, a shifted frame or a missing normalization each produces an error many orders of magnitude larger. The example tests use a tighter bound (16 eps) because they check the numbers quoted here.

## Common mistakes and limits

- Reading the time axis as the frame start. With `center=True` frame $m$ is centred on sample $mH$; with `center=False` it starts there.
- Comparing two STFTs with different `pad_mode`, window symmetry or `center`. They differ at the first and last frames and in leakage, and the difference is not an error in either.
- Using magnitude and phase from a very short or very long frame without checking the other axis. A good frequency picture can hide a smeared onset.
- A zero-padded `n_fft` larger than the window adds more bins but no resolution. The window length decides the resolution; padding only interpolates. This STFT has no separate `win_length`, so `n_fft` is both.
- No normalization means amplitudes depend on `n_fft` and on the window's coherent gain (chapter 05). Divide before comparing across settings.
- `n_fft` longer than the signal raises a `ValueError` when `center=False`. With `center=True` our STFT accepts any non-empty signal when `n_fft` is even.
- This doc covers one fixed resolution for all frequencies. The CQT, in chapter 08 (planned), uses a constant ratio of frequency to resolution, which suits the log-spaced notes of a guitar.

## Further reading

Start here:

- Müller, FMP Notebooks, [Discrete Short-Time Fourier Transform (STFT)](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C2/C2_STFT-Basic.html). Frames, hop and spectrograms in Python. The free companion of section 2.1.4 of Müller, [*Fundamentals of Music Processing*](https://doi.org/10.1007/978-3-030-69808-9), 2nd edition, 2021 (paywalled).
- librosa documentation, [`librosa.stft`](https://librosa.org/doc/latest/api/generated/librosa.stft.html). The conventions we match.

Going deeper:

- Smith, J. O., *Spectral Audio Signal Processing*, [The Short-Time Fourier Transform](https://ccrma.stanford.edu/~jos/sasp/Short_Time_Fourier_Transform.html) and [Constant-Overlap-Add (COLA) Cases](https://ccrma.stanford.edu/~jos/sasp/Constant_Overlap_Add_COLA_Cases.html). When shifted windows add up to a constant, and why.

Original source:

- Gabor, [Theory of communication. Part 1: The analysis of information](https://doi.org/10.1049/ji-3-2.1946.0074), J. IEE, 1946 (paywalled). The minimum time-bandwidth product.
- Allen and Rabiner, [A unified approach to short-time Fourier analysis and synthesis](https://doi.org/10.1109/PROC.1977.10770), Proc. IEEE, 1977 (paywalled; [free copy from Allen](https://jontalle.web.engr.illinois.edu/Public/Allen-pdf/AllenRabinerProc77.pdf)). Two ways to turn an STFT back into audio.
