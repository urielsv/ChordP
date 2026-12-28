# ChordP

A guitar voicing detector built from scratch to learn DSP, MIR and guitar physics. Everything in the repo, this glossary included, is in English.

## Music and guitar

**Note**:
A pitch with its octave, written in scientific pitch notation (`A2`, `C#4`).
_Avoid_: tone, pitch (alone)

**Pitch class**:
A **Note** without its octave (`A`, `C#`); one of 12.
_Avoid_: chroma (reserved for the chroma feature)

**Chord name**:
The label of a set of **Notes**: root, quality, extensions, omitted notes and inversion (`Amaj7/E`, `Amaj9 (no 5)`).
_Avoid_: chord (alone, when the label is meant)

**Voicing**:
The specific **Notes**, with octaves, that sound together for one chord.
_Avoid_: chord shape

**Position**:
One (string, fret) pair on the fretboard; fret 0 is the open string.

**Fingering**:
A set of **Positions** that produces a **Voicing**. A **Voicing** usually has several candidate **Fingerings**, ranked by probability.
_Avoid_: shape, grip, tab

## Tuning

**Cents**:
Unit of pitch deviation: 1/100 of an equal-temperament semitone. A frequency $f$ deviates $1200\log_2(f/f_{ET})$ cents from its **Note**.

**Global offset**:
The tuning deviation shared by every string ($\mu_g$), e.g. a guitar tuned to A=442.

**String offset**:
The tuning deviation of one string ($\delta_s$), on top of the **Global offset**.

**Intonation**:
The extra deviation at a given **Position** ($\eta(s,k)$), caused by bridge compensation and finger pressure.

**Inharmonicity**:
How far a string's partials sit above integer multiples of $f_0$, measured by the coefficient $B$ in $f_n = n f_0\sqrt{1+Bn^2}$.

## Signals

**Sample rate**:
The number of samples per second, `sr` in code and $f_s$ in math. Every function in the **Core** takes it explicitly.
_Avoid_: fs, sampling frequency, rate (alone)

**Nyquist frequency**:
Half the **Sample rate**, $f_s/2$. A tone above it cannot be represented and becomes an **Alias**.

**Alias**:
The frequency in $[-f_s/2, f_s/2]$ at which a tone above the **Nyquist frequency** appears once sampled: $f - f_s\operatorname{round}(f/f_s)$. The sign is the direction of the phasor's rotation; a spectrum shows its absolute value.
_Avoid_: folded frequency, ghost

**Aliasing**:
The effect of two or more frequencies producing identical samples, so that the higher one is mistaken for its **Alias**.

**Complex number**:
A point $a + bi$ in the plane, with real part $a$, imaginary part $b$ and the rule $i^2 = -1$. Its length is $|a + bi| = \sqrt{a^2 + b^2}$, called magnitude in a spectrum. Multiplying by $i$ is a quarter turn.

**Euler's formula**:
$e^{i\theta} = \cos\theta + i\sin\theta$: the point at angle $\theta$ on the unit circle.

**Phasor**:
A point turning on a circle around the origin, $a\,e^{i\theta}$: it starts from $a$ and the radius is $|a|$. With $a = 1$ it is on the unit circle. A real cosine is the sum of two phasors turning in opposite directions.
_Avoid_: complex exponential (in prose), rotating vector

**Phase (of a wave)**:
Where in its turn a wave is at the first sample: the $\varphi$ of $A\cos(2\pi ft + \varphi)$, and the angle of its **Bin**. Not the **Phase** of the roadmap.

**Probe**:
A wave of known frequency that multiplies the signal before averaging, to measure how much of that frequency it holds. In a **DFT**, a **Phasor** that turns backwards.

**Orthogonal**:
Said of two waves when one of them times the **Probe** of the other sums to zero. **Phasors** that make different whole numbers of turns are orthogonal (unless they are **Aliases**), so each frequency is measured without the others.

**DFT**:
The discrete Fourier transform, $X[k] = \sum_n x[n]\,e^{-i2\pi kn/N}$: the sums of the products of $N$ samples with $N$ **Probes**. $X[k]/N$ is the center of mass of the signal times the $k$-th phasor.

**Bin**:
One output index $k$ of a **DFT**, standing for the frequency $k f_s/N$. Bins above $N/2$ stand for negative frequencies.
_Avoid_: frequency (alone)

**Inverse DFT**:
The way back from **Bins** to samples, $x[n] = \frac1N\sum_k X[k]\,e^{+i2\pi kn/N}$.

**FFT**:
Any algorithm that computes the **DFT** in $O(N\log N)$. The **Core** calls `numpy.fft`; chapter 04 has a learning radix-2 version.

**Radix-2**:
The **FFT** that splits a length-$N$ transform into two of length $N/2$ (even and odd samples), so $N$ must be a power of two.

**Twiddle factor**:
The phasor $e^{-i2\pi k/N}$ that multiplies the odd half in a **Radix-2** step.

**Analysis window**:
A function $w[k]$ that multiplies a frame before its FFT to soften the cut at its edges. Here: rectangular, Hann, Hamming, Blackman.
_Avoid_: window (alone, when a time span is meant: say frame)

**Periodic window**:
An **Analysis window** of length $N$ that is the first $N$ samples of the symmetric window of length $N+1$. The default, as in librosa's `fftbins=True`; the right form for spectral analysis.
_Avoid_: DFT-even window

**Symmetric window**:
An **Analysis window** with $w[k] = w[N-1-k]$. The form used in filter design.

**Spectral leakage**:
Energy of a tone appearing in bins away from its frequency, because the frame cuts the signal off. It is strongest when the tone is between bins.
_Avoid_: smearing

**Main lobe**:
The central peak of a window's spectrum. Its null-to-null width, in bins, sets how close two tones can be and still be separated.

**Side lobe**:
Any peak of a window's spectrum outside the **Main lobe**. The highest one, in dB below the peak, measures how far a loud tone leaks.

**STFT**:
The short-time Fourier transform: one **FFT** of each windowed **Frame**, giving a complex array of shape `(1 + n_fft // 2, n_frames)`. Unnormalized, with librosa's conventions.
_Avoid_: spectrogram (that is its magnitude, usually in dB)

**Frame**:
One `n_fft`-sample slice of the signal that the **STFT** windows and transforms.

**Hop**:
The distance in samples between the starts of two consecutive **Frames** (`hop_length`). `n_fft - hop` samples overlap.

**Center padding**:
With `center=True`, `n_fft // 2` zeros are added on each side so that frame `m` is centered on sample `m * hop`.

**Time-frequency trade-off**:
A longer **Frame** resolves frequencies more finely and times more coarsely, and the reverse. The product of the two resolutions cannot be made small by any choice of `n_fft`.
_Avoid_: uncertainty principle (that name is for the continuous-time bound)

**Decibel**:
A ratio of amplitudes on a log scale: $a/a_0$ is $20\log_{10}(a/a_0)$ dB. Each factor of 10 in amplitude is 20 dB, and halving is −6.02 dB.
_Avoid_: dB as an absolute loudness, without saying relative to what

**Onset**:
The moment a sound starts. The true onset of a **Strum** is the onset of its first note, and the detector aims for one onset per **Strum**.
_Avoid_: attack (the whole rise, not its start), transient

**Onset strength**:
A **Stage** that turns a magnitude spectrogram into one number per **Frame**, large where something starts.
_Avoid_: onset envelope, novelty function, detection function

**Spectral flux**:
Our **Onset strength**: the mean over bins of how much the log magnitude, in **Decibels** and floored 80 dB below the clip's peak, rose since the **Frame** `lag` **Hops** back, with falls counted as zero (**Half-wave rectification**).

**Onset picking**:
A **Stage** that turns an **Onset strength** curve into the **Frames** of the onsets: local peaks above the **Adaptive threshold**, at least a wait apart.
_Avoid_: peak picking (alone)

**Half-wave rectification**:
Replacing negative values by 0, $\max(0, x)$. The **Spectral flux** uses it so that a fading string adds nothing.

**Adaptive threshold**:
The local mean of the **Onset strength**, scaled to [0, 1], plus a constant `delta`. A peak must rise above it to count, so a loud passage needs a bigger peak than a quiet one.

**Frame time**:
The time given to a value computed from a **Frame**. For the **Spectral flux** it is the first sample that frame `m` holds and frame `m - 1` does not, and 0 for the frames compared with the silence before the clip. librosa gives the last such sample, one **Hop** later.

**White noise**:
A signal whose samples are independent random numbers from the same bell curve: a hiss with the same strength at every frequency, on average.

**Tempo**:
The number of beats per minute (BPM). Strums 0.5 s apart are 120 BPM.

**Autocorrelation**:
The dot product of a curve with a copy of itself shifted by $s$ samples, for every $s$. It is large at the shifts where the curve repeats, so the autocorrelation of the **Onset strength** peaks at the beat period.

## Strings and synthesis

**Partial**:
One sinusoidal component of a string's sound, at the frequency $f_n = n f_0\sqrt{1+Bn^2}$ for $n = 1, 2, \dots$ The $n=1$ partial is the fundamental. A **Partial** is not a harmonic unless $B = 0$.
_Avoid_: overtone (it counts from the second partial)

**Karplus-Strong**:
A plucked-string model: a delay line with a loss filter in a feedback loop, started with a burst of noise. The extended version (Jaffe and Smith) adds a **Fractional delay** and a **Dispersion allpass**.

**Fractional delay**:
A delay of a non-integer number of samples, made here with a first-order allpass filter. It lets a **Karplus-Strong** loop sound at any frequency instead of only at $f_s/N$.
_Avoid_: interpolated delay

**Dispersion allpass**:
A cascade of allpass filters in the **Karplus-Strong** loop whose delay falls with frequency, so that the loop's **Partials** go sharp like those of a stiff string.

**Ground truth**:
The record of what a synthetic clip contains, one per note: string, fret, MIDI note, onset (s), exact $f_0$, $B$ and **Cents** offset. A **Progression**'s groups the notes by **Strum**, each with its onset and end (s). It serializes to JSON, with a schema version.
_Avoid_: labels, annotations (these are for real recordings)

**Strum**:
Playing the notes of a chord one after another with a fixed delay. "Down" starts at the lowest string, "up" at the highest.

## Project

**Core**:
The `chordp` package: our own implementation of every pipeline step, on top of numpy.

**Oracle**:
librosa, used only to check the **Core** in A/B tests, never imported by it.
_Avoid_: reference implementation, baseline

**A/B test**:
A test comparing a **Core** result with the **Oracle**'s within a documented tolerance.

**Learning doc**:
A chapter of the book in `docs/learn/`. It teaches the idea, math, physics and code behind one feat from zero, using only what earlier chapters taught. Cited by number: "chapter 04".

**Cold reader**:
Whoever reviews a **Learning doc** knowing only the earlier chapters, marks each place they got lost and solves the exercises. See the [writing guide](writing-guide.md).

**Synthetic bench**:
Seeded synthetic guitar audio (Karplus-Strong) with exact ground truth, used to test and measure the pipeline.
_Avoid_: test bench, synthetic dataset

**Progression**:
Several **Strums** with a time for each, rendered into one clip with its **Ground truth**. The next strum stops the strings of the previous one.

**Evaluation bench**:
The `bench` package: a seeded set of **Synthetic bench** clips and the scorer that compares an **Estimator** with their **Ground truth**. The **Core** never imports it.
_Avoid_: test bench, benchmark

**Estimator**:
Anything that takes the audio of one **Strum** and returns the frequencies, in Hz, of the pitches it hears.

**Recall**:
The fraction of the true pitches of a **Strum** that an **Estimator** reported. For **Onsets**, the fraction of true onsets matched within ±50 ms.

**Precision**:
The fraction of the pitches an **Estimator** reported that are true. For **Onsets**, the fraction of reported onsets that match a true one.

**Octave error**:
A wrong estimated pitch with the pitch class of a true one, in another octave.

**Phase**:
One row of the roadmap in `docs/BRIEF.md` §8, specified as a parent issue with its tickets.

**Notebook**:
A marimo notebook stored as a plain `.py` file in a learning doc's `notebooks/` folder. It is linted, type-checked and run by pytest through its `test_*` cells.
_Avoid_: Jupyter notebook, `.ipynb`

**Stage**:
One step of the pipeline (STFT, CQT, ...), defined as a `typing.Protocol` in the **Core** so that our implementation or the **Oracle** can be injected. See ADR 0002.

**Debugger**:
The local Dash app started with `uv run python -m debugger`. It renders a **Synthetic bench** clip from its controls and shows each pipeline stage in **Panels**; the URL query string mirrors every control and **Feature flag** so a view can be shared.

**Panel**:
One section of the **Debugger** page, declared in `debugger/panels/`, in the module of its **Stage**.

**Feature flag**:
A named choice of the **Debugger**: the implementation of a **Stage**, an option of a stage, or whether a **Panel** is shown. A hidden panel is not computed. Flags are mirrored in the URL; the **Core** has no global switches.
_Avoid_: toggle, experiment

**A/B view**:
The debugger panel that runs two **STFT** implementations, picked by **Feature flags**, on the same clip and shows both spectrograms, their difference in dB, and the max error, RMS error and correlation.

**Composition root**:
The one package (`debugger/composition/`) that names the implementations of each **Stage**, in one module per stage. The **Debugger** builds its pickers from this registry. Everything else receives implementations as arguments.

**Waterfall**:
The **STFT** magnitude in dB drawn as a 3D surface over time and frequency, so each **Partial** is a ridge. In the **Debugger** it follows the time range of the 2D views.
_Avoid_: 3D spectrogram

**Time-range sync**:
The one **Debugger** callback that copies the time range of the 2D views into every 3D view's scene, as a Dash `Patch` built by `debugger/sync.py`.

**Phasor helix**:
The signal times $e^{-i2\pi ft}$ drawn as $(t, \operatorname{Re}, \operatorname{Im})$. Its center of mass (the mean of the points) is the $X[k]/N$ of the **DFT**, at a frequency $f$ that need not fall on a **Bin**. It leaves the time axis when $f$ matches a **Partial**. See [chapter 04](learn/04-dft-fft-and-phasors/README.md).
