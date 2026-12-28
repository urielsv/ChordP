# 10. Median filters and HPSS

Strum a chord and listen to the first tenth of a second. You hear two things at once: the pick scraping across the strings, a short click with no particular pitch, and then the strings ringing on the notes of the chord. Your ears keep them apart without effort. Can a program give you one without the other?

It can, well enough to hear. This line writes three files, the strum, its ringing part and its click, into the current folder. Play them before you read on:

```bash
uv run python docs/learn/10-median-filters-and-hpss/examples/two_parts.py
```

The program that did it needs no model of a guitar. It looks at the spectrogram as a picture and asks of every point whether it belongs to a horizontal line or to a vertical one. For the detector this matters because the click has energy at every frequency, and a search for notes can mistake parts of it for notes.

## Before you start

You need the DFT and its inverse from [chapter 04](../04-dft-fft-and-phasors/README.md), windows from [chapter 05](../05-windows-and-spectral-leakage/README.md), and the STFT, with its frames, hop and `center` padding, from [chapter 06](../06-time-frequency-uncertainty/README.md). [Chapter 07](../07-string-physics-and-karplus-strong/README.md) explains the partials of a string and the synthesizers that make the test sounds. From further back come semitones, cents and decibels ([chapter 01](https://github.com/urielsv/ChordP/blob/main/docs/learn/01-sound-pitch-and-decibels/README.md)) and the phase of a wave ([chapter 02](https://github.com/urielsv/ChordP/blob/main/docs/learn/02-complex-numbers-and-phasors/README.md)). Chapters [08](https://github.com/urielsv/ChordP/blob/main/docs/learn/08-constant-q-transform/README.md) and [09](https://github.com/urielsv/ChordP/blob/main/docs/learn/09-onset-detection/README.md) are the other ways this book looks at a spectrogram; nothing here depends on them.

After this chapter you can:

- median-filter a row of numbers by hand, and say what survives;
- build the two soft masks from two filtered values, and share a spectrogram cell between them;
- turn an STFT back into samples, and say why that works;
- tell which hop and window settings cannot be inverted, and which invert but amplify errors;
- choose the sizes of the two filters, with a reason in frames and bins.

## The idea

A **spectrogram** is the STFT's magnitude drawn as a picture: time runs to the right, frequency upwards. Two kinds of sound leave two kinds of shape in it.

- A ringing string holds its frequencies. Each partial is a **horizontal line**: one bin, many frames.
- A click lasts almost no time, and a very short event contains every frequency. It is a **vertical line**: one moment, many bins. (Take the DFT of a frame that is all zeros but a single 1: one term of the sum survives, a phasor of length 1, so every bin has magnitude 1.)

In the top panel of the figure, a held chord has five short bursts of noise added on purpose. Find the two kinds of line. The other two panels are what the method makes of it.

![Three spectrograms. The input has many thin horizontal lines and five bright vertical stripes. The harmonic part keeps the horizontal lines, with faint gaps where the stripes were. The percussive part keeps the stripes.](../../figures/10-median-filters-and-hpss/hpss-parts.png)

The lower panel holds two things besides the bursts. The first quarter of a second is the attack of the chord, which starts as abruptly as a click. And faint lines remain below about 700 Hz. Low partials sit only a few bins apart, so several of them fall inside one window along frequency, and its median is not zero there. They carry well under 1 % of the energy at those frequencies, and show because the colours reach 90 dB down.

This splitting is called **harmonic/percussive separation**, or **HPSS**. The **harmonic part** is what belongs to horizontal lines and the **percussive part** what belongs to vertical ones. The names come from music: a sustained string against a drum hit.

The tool that tells the lines apart is the **median filter**. Take a value and its neighbours, sort them, and keep the middle one. Slide along a row of the spectrogram doing this. A horizontal line survives, because all the neighbours are on the line too. A vertical line that crosses the row is one or two odd values among many ordinary ones; after sorting they sit at the end of the list, never in the middle, so they disappear. Now do the same along each column, and the roles swap: the click survives and the narrow partials disappear. The number of values the filter sorts is its **kernel** size. [Chapter 08](https://github.com/urielsv/ChordP/blob/main/docs/learn/08-constant-q-transform/README.md) calls the windowed wave of a CQT bin a kernel; here the word only counts values.

So you get two cleaned copies of the spectrogram, one that favours each kind of line. Each cell of the original is then shared between the two parts, in proportion to how strong the cell is in each copy. The weights are the **soft mask**. Finally both shared spectrograms are turned back into sound with the **inverse STFT**.

## An example by hand

Here is a spectrogram of 5 bins and 5 frames. Bin 2 holds a steady tone of magnitude 8. Frame 2 holds a click of magnitude 6. Everywhere else there is a little noise of magnitude 1, and where tone and click meet the cell reads 10.

| | frame 0 | frame 1 | frame 2 | frame 3 | frame 4 |
|---|---|---|---|---|---|
| **bin 4** | 1 | 1 | 6 | 1 | 1 |
| **bin 3** | 1 | 1 | 6 | 1 | 1 |
| **bin 2** | 8 | 8 | **10** | 8 | 8 |
| **bin 1** | 1 | 1 | 6 | 1 | 1 |
| **bin 0** | 1 | 1 | 6 | 1 | 1 |

Use kernels of 3. At the two ends of a row or a column there is a neighbour missing; we make it up by **mirroring**, edge value included: a row `a b c` is read as `a | a b c | c`.

**Along time**, to get $H$. In bin 2 the middle cell sees $8, 10, 8$, whose median is 8: the click is gone from the tone. In any other bin it sees $1, 6, 1$, whose median is 1: the click is gone altogether. $H$ is 8 along bin 2 and 1 elsewhere.

**Along frequency**, to get $P$. In frame 2 the crossing cell sees $6, 10, 6$, median 6: the tone is gone from the click. In any other frame it sees $1, 8, 1$: the tone is gone altogether. $P$ is 6 down frame 2 and 1 elsewhere.

**The masks.** The harmonic mask of a cell is $H^2/(H^2+P^2)$, and the percussive mask is what is left. Four cells tell the whole story:

| Cell | $\lvert X\rvert$ | $H$ | $P$ | harmonic mask | harmonic gets | percussive gets |
|---|---|---|---|---|---|---|
| tone, bin 2, frame 0 | 8 | 8 | 1 | 64/65 = 0.98 | 7.88 | 0.12 |
| click, bin 4, frame 2 | 6 | 1 | 6 | 1/37 = 0.03 | 0.16 | 5.84 |
| both, bin 2, frame 2 | 10 | 8 | 6 | 64/100 = 0.64 | 6.40 | 3.60 |
| noise, bin 0, frame 0 | 1 | 1 | 1 | 1/2 = 0.50 | 0.50 | 0.50 |

The tone goes almost whole to one part and the click to the other. The crossing is split, which is right, since it held both. The noise belongs to neither line and is shared equally. In every row the two parts add up to the original cell.

### Putting frames back together, by hand

Now the way back, on the smallest frame that shows it. A Hann window of 4 samples is $w = 0,\ 0.5,\ 1,\ 0.5$. The STFT multiplied each frame by $w$. Going back, each frame is multiplied by $w$ a second time and added at its place (the math below shows why this beats dividing by $w$ at once), so a sample has been weighted by $w^2 = 0,\ 0.25,\ 1,\ 0.25$ in each frame that holds it.

With a hop of 2, take a sample that sits at position 2 of one frame. It is also at position 0 of the next. Its two weights are $1 + 0 = 1$. The sample after it is at positions 3 and 1: $0.25 + 0.25 = 0.5$. So the overlapped sum is $1\cdot y$ in the first case and $0.5\cdot y$ in the second. Divide each sample by its own total weight and you have $y$ back.

With a hop of 4 the frames don't overlap. The sample at position 0 has a total weight of $0$: the only frame that holds it recorded nothing of it, and no division brings it back.

## The math

### Median filters and masks

Let $X[k, m]$ be the STFT at bin $k$ and frame $m$. The **median** of an odd number of values is the one in the middle after sorting. With kernel sizes $L_h$ (in frames) and $L_p$ (in bins), both odd:

$$H[k,m] = \operatorname{median}\big\{\,\lvert X[k, m+i]\rvert : -\tfrac{L_h-1}{2} \le i \le \tfrac{L_h-1}{2}\,\big\},$$

$$P[k,m] = \operatorname{median}\big\{\,\lvert X[k+i, m]\rvert : -\tfrac{L_p-1}{2} \le i \le \tfrac{L_p-1}{2}\,\big\}.$$

An event is removed only if it fills less than half of the kernel. That one sentence decides the sizes:

- A click is shorter than a frame, but frames overlap. With $n_\text{fft} = 2048$ and a hop of 512, it shows in about 4 of them. $L_h$ must be at least 9 for 4 frames to be a minority.
- A steady sine is not one bin wide. Through a Hann window it spreads over a main lobe of 4 bins ([chapter 05](../05-windows-and-spectral-leakage/README.md)). $L_p$ must be at least 9 too, and to remove a partial it helps to see the empty space on both sides of it.

The masks, with a **power** $p$:

$$M_h = \frac{H^p}{H^p + P^p}, \qquad M_p = \frac{P^p}{H^p + P^p}, \qquad X_h = M_h\,X, \qquad X_p = M_p\,X.$$

With $p = 1$ a cell is shared in proportion to the two medians, and with $p = 2$ in proportion to their squares, that is, to their powers. A larger $p$ pushes each cell towards one side. In the limit the mask is **binary**, 0 or 1. Soft masks leave fewer **artifacts**, audible traces of the processing that were not in the recording, and let a little more of one part into the other.

The same rule decides what happens to a partial whose pitch moves, in a vibrato or a bend. A bin holds it only while it is there, and once it stays less than half of $L_h$, $H$ loses it and the masks hand it to the percussive part. What counts is its speed in hertz. A semitone is about 6 % of the frequency, so the same bend moves a partial at 4000 Hz twice as many hertz per second as one at 2000 Hz, and the higher one is lost first.

A mask is a real number between 0 and 1, so it shrinks each complex cell and keeps its angle. Both parts carry the phase of the mixture. And $M_h + M_p = 1$, so $X_h + X_p = X$: nothing is lost and nothing is added.

The inverse STFT, below, is **linear**: the inverse of a sum is the sum of the inverses, because it only multiplies by fixed numbers and adds. So two parts that add up as spectrograms also add up as sound. A median filter is not linear.

A **margin** $\beta \ge 1$ makes the parts stricter:

$$M_h = \frac{H^p}{H^p + (\beta P)^p}, \qquad M_p = \frac{P^p}{P^p + (\beta H)^p}.$$

Now a part must be $\beta$ times stronger than the other just to get half of a cell. With $\beta > 1$ the masks add to less than 1, and what neither claims is the **residual**, $X - X_h - X_p$: sounds that draw no clear line.

### Why frames can be put back together

[Chapter 04](../04-dft-fft-and-phasors/README.md#going-back) showed that a DFT loses nothing. So the inverse DFT of column $m$ returns exactly what went into it: the samples $y$ around frame $m$, multiplied by the window. Write $w_m[t] = w[t - mH]$ for the window placed at frame $m$, which starts at sample $mH$ when the hop is $H$, and is zero elsewhere. Then the inverse DFT gives $f_m[t] = w_m[t]\,y[t]$.

With an untouched STFT you could divide any $f_m$ by its window. After a mask, the frames no longer agree: two overlapping frames give two different values for the same sample, and no signal has exactly this STFT. So ask for the signal whose windowed frames are **closest** to the ones you have. For each sample $t$ on its own, choose the value $y$ that makes the sum of squared differences smallest:

$$E(y) = \sum_m \big(w_m[t]\,y - f_m[t]\big)^2.$$

This is a calculus problem in one variable. Set the derivative to zero:

$$E'(y) = 2\sum_m w_m[t]\,\big(w_m[t]\,y - f_m[t]\big) = 0 \quad\Longrightarrow\quad y[t] = \frac{\sum_m w_m[t]\,f_m[t]}{\sum_m w_m[t]^2}.$$

That is the inverse STFT: inverse DFT of each column, window again, **overlap-add** (add the frames at their places), and divide by the sum of squared windows. The second window, which looked arbitrary in the example by hand, comes out of the least squares. It also fades each frame's edges. That helps, because a mask changes the spectrum and the change spreads over the whole frame, including the edges, where the samples had been faded to almost nothing. Griffin and Lim published this formula in 1984.

With `center=True` the STFT added $n_\text{fft}/2$ zeros on each side. The inverse cuts them off again, so the first and last samples of the clip are covered like all the others.

### When it cannot be done, and when it should not be trusted

The inverse also takes the number of samples you want back, the **length** of the clip. A sample with $\sum_m w_m[t]^2 = 0$ is under no window, or only under zeros of the window. It was never recorded:

| Setting | What is lost |
|---|---|
| hop $> n_\text{fft}$, any window | the gaps between frames |
| hop $= n_\text{fft}$, Hann or Blackman | one sample per frame, since $w[0] = 0$ |
| `center=False`, Hann or Blackman | sample 0, which is only ever under $w[0]$ |
| a length that goes past the last frame | the end of the clip |

Rectangular and Hamming windows never reach zero, so they invert even without overlap.

A sum that is not zero but **small** is a quieter trap. Suppose each frame's samples carry an error of size $\varepsilon$, independent from frame to frame: rounding, noise, or the disagreement that a mask creates. Errors that have nothing to do with each other add in energy, not in size, because the product of two of them averages to zero ([chapter 01](https://github.com/urielsv/ChordP/blob/main/docs/learn/01-sound-pitch-and-decibels/README.md#decibels) shows this for two sounds). The numerator adds the errors weighted by $w_m[t]$, so its energy is $\varepsilon^2 \sum_m w_m[t]^2$, its size is $\varepsilon\sqrt{\sum w_m^2}$, and after the division

$$\text{error in } y[t] = \frac{\varepsilon}{\sqrt{\sum_m w_m[t]^2}}.$$

The factor $1/\sqrt{\sum w_m^2}$, taken where it is largest, is the **noise gain** of the setting. The figure shows the sum for a Hann window of 2048 samples. Look at how low each curve dips, on a logarithmic scale.

![Four curves of the sum of squared windows over 4096 samples. Hop 512 is flat at 1.5. Hop 1024 ripples between 0.5 and 1. Hop 1792 dips to 0.003, and hop 2000 to 0.000004.](../../figures/10-median-filters-and-hpss/hpss-window-power.png)

| Hop | 512 | 1024 | 1536 | 1792 | 2000 | 2048 |
|---|---|---|---|---|---|---|
| Smallest sum | 1.5 | 0.5 | 0.043 | 0.0029 | 0.0000037 | 0 |
| Noise gain | 0.82 | 1.4 | 4.8 | 19 | 522 | ∞ |

At a hop of 1792 every error near a frame edge comes out 19 times larger. At 2000, more than 500 times. The clip itself still inverts exactly, because its frames agree with each other. A masked STFT does not, and the result is a train of loud clicks at the frame rate.

## The code

The filter pads one line by mirroring it, lays out every window as a row, and keeps the middle value of each. `np.partition(a, k)` puts at position `k` the value a full sort would put there, without sorting the rest ([`median.py`](https://github.com/urielsv/ChordP/blob/main/src/chordp/dsp/median.py)):

```python
half = size // 2
padded = np.pad(line, half, mode="symmetric")  # d c b a | a b c d
windows = np.lib.stride_tricks.sliding_window_view(padded, size)  # one row per value
filtered = np.partition(windows, half, axis=-1)[:, half]
```

The separation is the two filters and the two masks. `axis=1` runs along time, `axis=0` along frequency ([`hpss.py`](https://github.com/urielsv/ChordP/blob/main/src/chordp/dsp/hpss.py)):

```python
magnitude = np.abs(spec)
H = median_filter(magnitude, kernel_harmonic, axis=1)
P = median_filter(magnitude, kernel_percussive, axis=0)
harmonic = spec * soft_mask(H, P, power, margin)
percussive = spec * soft_mask(P, H, power, margin)
```

`soft_mask` divides both medians by the larger one before it raises them to the power, so a large $p$ cannot overflow. Where both medians are zero it returns ½ at margin 1, so that the parts still add up, and 0 otherwise.

The inverse STFT is the formula, line by line ([`istft.py`](https://github.com/urielsv/ChordP/blob/main/src/chordp/dsp/istft.py)):

```python
window = get_window(config.window, n_fft)
frames = np.fft.irfft(spec, n=n_fft, axis=0).T * window  # inverse DFT, window again
for m in range(n_frames):
    added[m * hop : m * hop + n_fft] += frames[m]  # numerator
    window_power[m * hop : m * hop + n_fft] += window**2  # denominator
```

`irfft` undoes the `rfft` of chapter 06: it takes bins 0 to $n_\text{fft}/2$, fills in the mirror images ([chapter 04](../04-dft-fft-and-phasors/README.md)) and returns $n_\text{fft}$ real samples. What follows cuts off the padding, raises `ValueError` if `window_power` is zero anywhere, and returns `added / window_power`.

## Try it

### Hear the two parts

You ran the script at the top. Before you listen again, predict: which of the two files is louder, and in which do you expect the pick attack?

<details markdown="1">
<summary>What you should hear</summary>

`harmonic.wav` should be the chord with softened attacks, and `percussive.wav` a brief rasp at the start, then close to silence. The script prints 72 % and 11 % of the strum's energy. They don't add to 100 %. Energies add for unrelated sounds, but these two carry the mixture's phase in every cell, so they are in step, like the two copies of a sound in [chapter 01](https://github.com/urielsv/ChordP/blob/main/docs/learn/01-sound-pitch-and-decibels/README.md#decibels), and their product counts too. In the first 0.2 s the percussive part holds 14 % of the energy, and after 0.5 s only 0.1 %.

</details>

### Turn the knobs

Start the debugger and open the same strum:

```bash
uv run python -m debugger
# http://127.0.0.1:8050/?synth=karplus-strong&strum=30
```

The "HPSS" panel has a player for each part. Predict what each change does, then try it:

1. Set the harmonic kernel to 1.
2. Set the margin to 3 and read the line above the players.
3. Set the hop to 2000.

<details markdown="1">
<summary>What you should see</summary>

1. The median of one value is the value itself, so $H = \lvert X\rvert$. The harmonic mask now favours every strong cell, clicks included, and the percussive part gets much weaker.
2. Both players lose sound, and the line reports how much of the clip's energy neither part claimed.
3. The panel warns that the hop amplifies errors up to 522 times, and scales the players down so they don't clip. You hear a row of clicks.

</details>

## Side trips

### Side trip: why the median and not the mean

The mean of a window is the obvious way to smooth a row, and it fails here. In the figure, one bin holds a steady partial with a little ripple, two clicks, the second two frames long, and, from frame 60, a second note. Compare what the two filters do at the clicks and at the step.

![A row of values with a ripple around 4, spikes to 20 at frames 15, 40 and 41, and a step up to 10 at frame 60. The mean of 9 turns each spike into a wide plateau and the step into a ramp. The median of 9 follows the level without the spikes and keeps the step sharp.](../../figures/10-median-filters-and-hpss/hpss-median-vs-mean.png)

The mean spreads each click over 9 frames. The median ignores it, and keeps the step sharp. The reason is that the two numbers answer different questions. Ask which single number $c$ is closest to the values $x_1, \dots, x_L$. If "close" means a small sum of squares, $\sum (x_i - c)^2$, the derivative is $-2\sum(x_i - c)$, and it vanishes when $c$ is the **mean**. If "close" means a small sum of distances, $\sum \lvert x_i - c\rvert$, each term has slope $+1$ when $c$ is above $x_i$ and $-1$ when below. So

$$\frac{d}{dc}\sum_i \lvert x_i - c\rvert = (\text{number of values below } c) - (\text{number above } c),$$

which changes sign where as many values are below as above. That point is the **median**.

Now let one value grow without limit. In the sum of squares its error is squared, so it pulls harder the farther it goes, and the mean follows it: $x_i$ moves the mean by $x_i/L$. In the sum of distances it counts as one value above $c$, the same whether it is 10 or a million. The median can be pushed arbitrarily far only when half of the values are outliers.

You can measure the difference on the chord with five noise bursts of the first figure, where both true parts are known. The score is the **SDR**, the energy of a true part over the energy of the error in its estimate, in [decibels](https://github.com/urielsv/ChordP/blob/main/docs/learn/01-sound-pitch-and-decibels/README.md#decibels): higher is better, and at 0 dB the error is as strong as the part. Replacing both median filters with mean filters drops it from 17.7 / 5.2 to 13.8 / 1.4 dB (harmonic / percussive). The median has a price: the median of a sum is not the sum of the medians. The tools that rely on that rule, the DFT first among them, say nothing about what a median filter does to a sound.

### Side trip: is a bent note a drum?

"Harmonic/percussive" suggests strings on one side and drums on the other. The method knows nothing about instruments, only about lines. A string that you bend draws a slanted line, and a steep enough slant looks vertical to the filters.

The figure shows one G3 (the open third string) bent up a **whole step**, the pitch of two frets, in 0.2 s. That is an ordinary guitar bend. Follow a low partial and a high one into the two lower panels.

![Three spectrograms of a note with 20 partials that rises at 0.9 s. In the harmonic part the low partials continue through the bend and the high ones are interrupted. In the percussive part the high partials appear only during the bend.](../../figures/10-median-filters-and-hpss/hpss-bend.png)

The low partials stay harmonic and the high ones move to the percussive part for as long as the bend lasts. A bend raises all partials by the same ratio, so partial 10 climbs 10 times as many hertz per second as the fundamental. It leaves its bin that much sooner, and when it stays less than half of the harmonic kernel, $H$ no longer holds it. These are the shares of a single sine called percussive:

| | 196 Hz | 1000 Hz | 2000 Hz | 4000 Hz |
|---|---|---|---|---|
| vibrato of ±25 cents | 0 % | 0 % | 0 % | 0 % |
| vibrato of ±50 cents | 0 % | 0 % | 0 % | 8 % |
| vibrato of ±100 cents | 0 % | 0 % | 8 % | 28 % |
| bend of 4 semitones/s | 0 % | 0 % | 0 % | 52 % |
| bend of 10 semitones/s | 0 % | 1 % | 82 % | 100 % |
| bend of 24 semitones/s | 0 % | 79 % | 100 % | 100 % |

The vibrato here swings 6 times a second. So a normal vibrato stays harmonic, and a quick bend loses its brightness to the percussive part. Listen to it:

```python
from chordp.synth.wav import write_wav
from debugger.figures.hpss import bent_note
from separation import SR, separate  # run from this chapter's examples/ folder

for name, clip in zip(("harmonic", "percussive"), separate(bent_note())):
    write_wav(f"bend-{name}.wav", clip, sr=SR)
```

FitzGerald's paper reports the same from commercial recordings: guitar parts whose pitch keeps changing end up in the percussive waveform.

### Side trip: the best mask there could be

The median filters are a way to guess a mask. On a test signal we can stop guessing: we have the true tones $a$ and the true clicks $b$, so we can compute the mask $\lvert A\rvert^2 / (\lvert A\rvert^2 + \lvert B\rvert^2)$ from their STFTs. It is called the **ideal ratio mask**. It is cheating, and that makes it useful: it shows how much a mask could ever recover. The scores are SDR, the energy of a true part over the energy of its error in dB, on the chord with five noise bursts.

| Mask | harmonic | percussive |
|---|---|---|
| mean filters | 13.8 dB | 1.4 dB |
| median filters | 17.7 dB | 5.2 dB |
| ideal ratio mask | 27.6 dB | 15.2 dB |

Two conclusions follow. There are about 10 dB between our guess and the best guess. And the best is not perfect: where both sounds share a cell, the mixture has one phase, the two sources had two, and a real number between 0 and 1 cannot turn it.

Music source separation systems that split a song into vocals, drums, bass and the rest have mostly worked the same way: a neural network predicts a mask for each source from the mixture's magnitudes, and the mixture's phase is reused. The score of the ideal mask is then taken as the ceiling for the whole family. Défossez and colleagues' Demucs left the spectrogram and works on the waveform directly. In the 2019 version of their paper it stayed below the ideal mask on every source. In the April 2021 revision, an improved model trained with 150 extra songs scored 7.6 dB on the bass of the test songs, above the ideal mask's 7.1 dB. Their SDR is another measure, BSS-eval: among other differences from the plain ratio used here, it does not count a wrong level as an error. Their decibels can't be compared with the ones above.

So the STFT, mask and inverse STFT of this chapter are the frame of much larger systems. What they changed first is how the mask is guessed.

## Exercises

**1.** Median-filter the row `2 2 9 2 2 7 7 7` with a kernel of 3, mirroring at the ends. What happened to the 9, and to the step from 2 to 7? What would a mean of 3 have done?

<details markdown="1">
<summary>Solution to exercise 1</summary>

The mirrored row is `2 | 2 2 9 2 2 7 7 7 | 7`, and the medians are `2 2 2 2 2 7 7 7`. The spike is gone and the step is exactly where it was, still sharp. A mean of 3 would turn the 9 into three values of 4.33, and the step into a ramp, 3.67 and 5.33.

</details>

**2.** A cell has $\lvert X\rvert = 12$, $H = 9$ and $P = 3$. How much goes to each part with (a) $p = 1$, (b) $p = 2$, (c) $p = 2$ and margin 2? How much is left over in (c)?

<details markdown="1">
<summary>Solution to exercise 2</summary>

(a) $M_h = 9/12$, so 9 and 3. (b) $M_h = 81/90 = 0.9$, so 10.8 and 1.2. (c) $M_h = 81/(81+36) = 0.69$ and $M_p = 9/(9+324) = 0.027$, so 8.31 and 0.32, and $12 - 8.31 - 0.32 = 3.37$ is left over.

</details>

**3.** With a window of 4 samples, find the total weight of each sample and the noise gain for (a) Hann with a hop of 3, (b) rectangular with a hop of 4, (c) Hann with a hop of 4. (d) Two frames of a Hann STFT start at samples 0 and 2. After a mask, their inverse DFTs give $f_0 = 0, 2, 6, 4$ and $f_1 = 0, 2, 10, 6$. Rebuild samples 1 to 5.

<details markdown="1">
<summary>Solution to exercise 3</summary>

(a) Frames start at 0, 3, 6, so the pattern repeats every 3 samples. The first of them is at positions 0 and 3: $0 + 0.25$. The second is at position 1: $0.25$. The third is at position 2: $1$. The smallest is 0.25, so the gain is $1/\sqrt{0.25} = 2$.

(b) Every sample is under one window of value 1. Gain 1: it inverts.

(c) The sample at position 0 has weight 0. It cannot be inverted.

(d) Add $w\,f$ over the frames that hold each sample and divide by the sum of $w^2$: sample 1 is $(0.5\cdot2)/0.25 = 4$, sample 2 is $(1\cdot6 + 0)/1 = 6$, sample 3 is $(0.5\cdot4 + 0.5\cdot2)/0.5 = 6$, sample 4 is $10/1 = 10$ and sample 5 is $(0.5\cdot6)/0.25 = 12$. At sample 3 the two frames disagree, one says 8 and the other 4, and least squares answers 6.

</details>

**4.** A click lasts 10 ms. At 22 050 Hz, with $n_\text{fft} = 2048$ and a hop of 512, roughly how many frames contain it? What is the smallest harmonic kernel that removes it? The default kernel is 17 frames: how much time is that, and how much if the recording were at 44 100 Hz with the same $n_\text{fft}$ and hop?

<details markdown="1">
<summary>Solution to exercise 4</summary>

A frame lasts $2048/22050 = 93$ ms and a new one starts every 23 ms. A 10 ms click falls in about 4 frames (5 if it straddles one more edge). It must be less than half of the kernel: 9 frames for 4, 11 for 5. A kernel of 17 frames covers $17\cdot512/22050 = 0.39$ s, and at 44 100 Hz half of that, 0.20 s. Kernels are counted in frames and bins, so what they mean in seconds and hertz follows the STFT settings.

</details>

**5.** With margin 1, the two clips add up to the original, although each went through its own inverse STFT. Show which property of the inverse STFT this needs, step by step. Would it still hold with binary masks? With masks made from a mean filter?

<details markdown="1">
<summary>Solution to exercise 5</summary>

It needs the inverse STFT to be linear, and every step of it is: the inverse DFT, the multiplication by the window, the additions and the division by a number that depends only on the settings. So `istft(a) + istft(b)` equals `istft(a + b)`, and $a + b = X$, which inverts to $y$. Only one thing was needed, masks that add to 1. Binary masks that give every cell to exactly one side qualify, and so do masks from any other filter.

</details>

**6.** (Python.) Feed white noise, `np.random.default_rng(0).standard_normal`, to HPSS. It draws no lines. Predict where its energy goes at margin 1 and at margin 3, then check with `separate` from [`examples/separation.py`](examples/separation.py).

<details markdown="1">
<summary>Solution to exercise 6</summary>

```python
import numpy as np
from separation import SR, energy_share, separate
from chordp.dsp.hpss import HpssConfig

y = 0.2 * np.random.default_rng(0).standard_normal(2 * SR)
for margin in (1.0, 3.0):
    h, p = separate(y, HpssConfig(margin=margin))
    print(margin, energy_share(h, y), energy_share(p, y), energy_share(y - h - p, y))
```

Save the script inside `examples/`, or paste it into `uv run python` started in that folder; from anywhere else, Python does not find `separation`. At margin 1 each part gets 25 to 27 % of the energy. Each cell is split about in halves, and half the amplitude is a quarter of the energy. At margin 3 each part keeps under 2 % and 61 % is left out.

</details>

**7.** (Python.) `bend_share(pitch, rate)` in [`examples/experiments.py`](examples/experiments.py) makes a sine that rises without stopping, at `rate` semitones per second, and returns the share that is called percussive. For a partial at 2000 Hz, find the rate at which the share is one half. Then predict whether it is higher or lower for a partial at 4000 Hz.

<details markdown="1">
<summary>Solution to exercise 7</summary>

Try rates, or bisect between 4 (0 %) and 10 (82 %). Save the script inside `examples/`, or paste it into `uv run python` started in that folder:

```python
from experiments import bend_share

for rate in (6, 7, 8, 9):
    print(rate, bend_share(2000, rate))
```

It prints 4 %, 22 %, 49 % and 71 %, so the answer is about 8 semitones per second. At 4000 Hz it is lower: a semitone is twice as many hertz there, so the partial leaves a bin twice as fast, and about half the rate is enough. Check it with `bend_share(4000, 4)`, which gives 52 %.

</details>

## In this project

**Where the code is.** [`dsp/median.py`](https://github.com/urielsv/ChordP/blob/main/src/chordp/dsp/median.py), [`dsp/hpss.py`](https://github.com/urielsv/ChordP/blob/main/src/chordp/dsp/hpss.py) and [`dsp/istft.py`](https://github.com/urielsv/ChordP/blob/main/src/chordp/dsp/istft.py), each stage behind a Protocol with a librosa adapter in `reference/`. The note pipeline will be able to run with or without HPSS; whether it helps to find notes is not measured yet.

**The score.** For a part whose true value $s$ is known and an estimate $\hat s$, the **SDR** (signal-to-distortion ratio) is $10\log_{10}\big(\sum s^2 / \sum (s - \hat s)^2\big)$, in dB. The test clip is a held C major plus five 10 ms bursts of noise, 12.4 dB quieter than the chord.

**Kernel sizes.** SDR harmonic / percussive on that clip, with $n_\text{fft} = 2048$, hop 512, $p = 2$, margin 1. Rows are the harmonic kernel in frames, columns the percussive kernel in bins:

| | 9 | 17 | 31 | 61 | 101 |
|---|---|---|---|---|---|
| **5** | 12.5 / 0.0 | 14.7 / 2.3 | 18.1 / 5.7 | 19.4 / 7.0 | 19.0 / 6.6 |
| **9** | 12.4 / −0.1 | 14.6 / 2.2 | 18.4 / 5.9 | 20.3 / 7.9 | 20.4 / 8.0 |
| **17** | 11.9 / −0.6 | 14.0 / 1.6 | **17.7 / 5.2** | 19.6 / 7.1 | 19.7 / 7.3 |
| **31** | 11.1 / −1.3 | 13.0 / 0.6 | 16.6 / 4.1 | 18.5 / 6.1 | 18.7 / 6.2 |
| **61** | 8.1 / −4.3 | 9.8 / −2.6 | 12.9 / 0.5 | 14.8 / 2.4 | 15.1 / 2.7 |

A longer percussive kernel helps up to about 61 bins: the window then holds several partials and the gaps between them, so the median falls in a gap. A harmonic kernel longer than about 9 frames hurts here. The likely reason is that the notes decay and the clip is only 87 frames long, so a long median no longer matches the current level; we have not tested that on its own.

The **default is (17, 31)**. librosa uses (31, 31). Over 36 clips (3 chords, both synthesizers, 2 seeds, 3 click levels) the mean scores are 11.3 / 1.0 dB for (17, 31) against 10.4 / 0.1 for (31, 31) and 9.5 / −0.8 for (17, 17). (9, 31) did better still, 12.4 / 2.1. We did not move the default that far: these clips are synthetic, their clicks are 15 frames apart, which favours short kernels, and real recordings arrive in a later phase. FitzGerald, at 44 100 Hz with $n_\text{fft} = 4096$, used 17 for both and found that the quality did not change much between 15 and 30.

**Power and margin**, at (17, 31):

| Power (margin 1) | 0.5 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|
| SDR | 10.3 / −2.1 | 13.9 / 1.5 | 17.7 / 5.2 | 19.4 / 7.0 | 19.7 / 7.3 |

| Margin (power 2) | 1 | 1.5 | 2 | 3 | 5 |
|---|---|---|---|---|---|
| SDR | 17.7 / 5.2 | 14.8 / 7.4 | 12.6 / 8.4 | 9.6 / 9.2 | 6.3 / 9.6 |
| Energy left out | 0 % | 0.9 % | 2.9 % | 8.3 % | 20.5 % |

The default power is 2, as in librosa. Higher powers score higher on this clip, at the cost of harsher masks. The default margin is 1, so that nothing is lost. A margin cleans the percussive part and takes sound away from the harmonic one.

**Choices, with their alternatives:**

- **One margin for both parts.** librosa also accepts a pair.
- **No binary mask.** It is the limit of a large power. Driedger, Müller and Disch use binary masks with their margin; we apply the margin to soft masks, as librosa does.
- **Mirrored edges** for the median. Padding with zeros would pull the medians down at the ends of the clip and at 0 Hz. scipy 1.18 mirrors wrongly for some line lengths when the kernel is about eight times longer than the line; ours follows the definition.
- **The inverse STFT raises** on a sample it cannot recover. librosa returns such samples undivided, without an error. A sum of squared windows up to $10^{-20}$ counts as zero, because Blackman's $w[0]$ is computed as $-1.4\cdot10^{-17}$.
- **It does not refuse a large noise gain.** Such a setting still inverts an untouched STFT exactly. The debugger's HPSS panel warns when the gain passes 10.

**Against librosa and scipy:**

| Compared | Largest difference | Tolerance in the test |
|---|---|---|
| Median filter and scipy's `median_filter(mode="reflect")`, which librosa runs | none | exact |
| HPSS and `librosa.decompose.hpss`, relative to the input's peak | $1.8\cdot10^{-16}$ | $10^{-12}$ |
| Inverse STFT and `librosa.istft`, on a masked STFT | $2.8\cdot10^{-16}$ | $10^{-10}$ |

The differences are rounding. A median picks one of its inputs and computes nothing, so only the masks and the FFTs round. A 2 s clip takes 25 to 35 ms, both transforms included, on the development machine.

**Debugger.** The "HPSS" panel has both spectrograms, a player for each part and the flags for the two kernels, power, margin and the implementations. The "HPSS A/B" panel compares one part between two implementations.

**Reproducing the numbers and figures.**

```bash
uv run python docs/learn/10-median-filters-and-hpss/examples/kernel_sweep.py
uv run python docs/learn/10-median-filters-and-hpss/examples/experiments.py
uv run python -m debugger.export hpss-parts
uv run python -m debugger.export hpss-kernel-sizes
uv run python -m debugger.export hpss-window-power
uv run python -m debugger.export hpss-median-vs-mean
uv run python -m debugger.export hpss-bend
uv run pytest docs/learn/10-median-filters-and-hpss
```

One more figure shows both parts as the two kernels grow together:

![Harmonic and percussive spectrograms for kernels of 5, 17 and 61. With 5 the click stripes remain visible in the harmonic part. With 17 and 61 they are gone.](../../figures/10-median-filters-and-hpss/hpss-kernel-sizes.png)

## What goes wrong

- **Swapping the axes.** Filtering along time gives the harmonic estimate. If your harmonic file contains the clicks and the percussive one a held chord, the two axes are exchanged.
- **Reading "percussive" as "drums".** It means short or fast-changing: pick attacks, but also the top of a quick bend, and some of the hiss.
- **A kernel too short for the event.** A click that shows in 4 frames survives a harmonic kernel of 5 or 7. Count in frames, not in the length of the sound.
- **A large hop to save time.** The STFT looks fine and inverts exactly until you change it. Then each frame edge clicks. Keep the hop at $n_\text{fft}/4$, and at most $n_\text{fft}/2$.
- **Dividing by the sum of the windows.** The frames were windowed twice, so the divisor is the sum of the **squared** windows. The wrong one gives a signal that wobbles in level at the frame rate.
- **Expecting the parts' energies to add up.** The signals add to the original. Their energies do not, because both parts carry the mixture's phase and so are not unrelated sounds.

## Summary

- A steady tone is a horizontal line in a spectrogram and a click a vertical one. A median filter along one direction removes the lines that cross it.
- A median removes whatever fills less than half its window, and keeps steps sharp. A mean does neither.
- Soft masks share each cell between the parts and keep the mixture's phase. At margin 1 the parts add up to the original.
- The inverse STFT windows each frame again, overlap-adds and divides by the sum of squared windows, which is the least-squares answer.
- Where that sum is zero the sample is lost. Where it is small, errors are amplified.

HPSS tidies the spectrogram but says nothing about which notes are in it. A string alone already draws a whole ladder of horizontal lines, and [chapter 11](../README.md) (planned) is about telling which of them are notes.

## Where to go next

Start here:

- *Video, 12 min.* Ted Moore, [FluCoMa HPSS (Harmonic Percussive Source Separation)](https://www.youtube.com/watch?v=Rd6yobjimXw), 2024. The same two filters and masks as a tool for sound designers.
- *Interactive page.* FluCoMa, [HPSS](https://learn.flucoma.org/reference/hpss/). Draws one row and one column of a guitar spectrogram before and after the median, with audio of the parts. It calls the kernel a filter size.
- *Notebook.* Müller, FMP Notebooks, [Harmonic–Percussive Separation](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C8/C8S1_HPS.html). Violin and castanets, step by step in Python, including the effect of the parameters.

Going deeper:

- *Paper.* Driedger, Müller and Disch, [Extending Harmonic-Percussive Separation of Audio Signals](https://archives.ismir.net/ismir2014/paper/000127.pdf), ISMIR, 2014. The margin (there called the separation factor) and the residual, with applause as an example of neither.
- *Paper.* Défossez, Usunier, Bottou and Bach, [Music Source Separation in the Waveform Domain](https://arxiv.org/abs/1911.13254), 2019. Demucs, with a clear account of how mask-based systems work and of the ideal ratio mask. The link is to the April 2021 revision.
- *Documentation.* librosa, [`librosa.decompose.hpss`](https://librosa.org/doc/latest/api/generated/librosa.decompose.hpss.html). The parameters we match.

Original sources:

- *Paper.* FitzGerald, [Harmonic/Percussive Separation using Median Filtering](https://arrow.tudublin.ie/argcon/67/), DAFx, 2010 ([PDF from the conference](https://dafx10.iem.at/papers/DerryFitzGerald_DAFx10_P15.pdf)). Four pages. The method of this chapter. It credits the idea of horizontal and vertical lines to Ono and colleagues, whose 2008 method smoothed the spectrogram iteratively; the median filters were simpler and about twice as fast.
- *Paper.* Griffin and Lim, [Signal estimation from modified short-time Fourier transform](https://doi.org/10.1109/TASSP.1984.1164317), 1984 (paywalled). The least-squares inverse.
