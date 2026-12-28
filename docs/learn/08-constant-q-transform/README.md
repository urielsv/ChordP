# 08. The constant-Q transform

On the open low E string, going up one fret raises the note by 5 Hz. On the high E string at fret 12, going up one fret raises it by 39 Hz. To your fingers and your ear both are one semitone. The STFT of chapter 06 has one ruler for the whole neck, with a mark every so many hertz. What would a transform look like if its ruler were the fretboard?

## Before you start

You need [chapter 04](../04-dft-fft-and-phasors/README.md) (a bin as an average of products with a probe, and the inverse DFT), the main lobe and side lobes of a Hann window from [chapter 05](../05-windows-and-spectral-leakage/README.md), and the trade between time and frequency from [chapter 06](../06-time-frequency-uncertainty/README.md).

After this chapter you can:

- say how long you must listen to tell two neighbouring notes apart, anywhere on the neck;
- compute a bin of a constant-Q transform by hand;
- read a note and its partials from the pattern they make on a log-frequency axis;
- write a constant-Q bin in Python and use it to separate two notes a semitone apart;
- count the cost of the direct method, and explain how an FFT lowers it;
- choose the number of bins per octave, knowing what it costs in time.

Three sections are marked **Side trip**. The rest of the chapter doesn't need them.

## The idea

Take an STFT with 2048 samples per frame at 22 050 Hz. Its bins are 10.8 Hz apart. Here is where some notes of the E strings fall:

| Notes | Frequencies | Position in bins |
|---|---|---|
| E2 and F2, low string, frets 0 and 1 | 82.4 and 87.3 Hz | 7.7 and 8.1 |
| E5 and F5, high string, frets 12 and 13 | 659.3 and 698.5 Hz | 61.2 and 64.9 |

The two low notes share bin 8. The octave from E2 to E3 has 12 notes and fewer than 8 bins to put them in, while the octave from E5 to E6 has 61. The ruler is too coarse at one end of the neck and finer than we need at the other.

A longer frame gives finer bins, but for every note at once. A frame long enough for the low E would blur the timing of the high notes, which never needed it. So let each note have its own frame. How long should it be?

Two notes that start in step drift apart, and to tell them apart you must wait until one has gained about a full turn on the other. E2 and F2 differ by 4.9 Hz, so that takes 1/4.9 of a second, 204 ms. E5 and F5 differ by 39 Hz and need 26 ms. Now count how many times the lower note vibrates during the wait: 82.4 × 0.204 = 16.8 cycles. For E5, 659.3 × 0.0255 = 16.8 cycles again. **The time changes along the neck, but the number of cycles does not**, because a semitone is the same *ratio* everywhere.

That is the design. Each bin gets a window that holds the same number of cycles of its own frequency. This number is called **Q**, and the result is the **constant-Q transform** (CQT). Its bins are spaced by equal ratios, with a fixed number of them in every octave.

The left side of the next figure shows the probes of three bins, an octave apart, already multiplied by their windows. This transform has three bins per semitone, so its windows are three times as long as the wait we just computed. Compare their lengths, and then the widths of their peaks on the right.

![Left: windowed waves of E2, E3 and E4, lasting 624, 312 and 156 ms, each with the same number of cycles. Right: their spectra on a note axis, three peaks with the same shape and width.](../../figures/08-constant-q-transform/cqt-kernels.png)

Each octave up halves the window. In hertz the peak then becomes twice as wide, and on an axis of notes, where an octave is always the same distance, the three peaks are copies of each other. (The dashed line is for later.)

Here is the same C major chord through both transforms, drawn on the same axis of notes. Look at the lower half.

![The spectrogram of a C major chord. Left, the STFT: the low notes are wide bands that nearly touch, and the high ones are thin. Right, the CQT: every partial is a line of the same thickness, and the low notes start and end with long blurs.](../../figures/08-constant-q-transform/cqt-vs-stft.png)

In the STFT the lines get thicker towards the bass until neighbouring strings nearly touch. In the CQT they have one thickness. The price is on the same picture: at the left and right edges, the lower the note, the longer the blur. The low E needs a window of 624 ms, and nothing that happens inside it has a precise time.

## An example by hand

### Eight samples, two windows

Take one second sampled at 8 Hz:

$$x = 1,\ 1,\ 1,\ 1,\ 1,\ -1,\ -3,\ -1.$$

It was made from two sounds. A slow square wave, $1, 1, 1, 1, -1, -1, -1, -1$, lasts the whole second. A 2 Hz cosine of amplitude 2, whose samples are $2, 0, -2, 0$, sounds only in the second half.

We use one bin per octave, at 1 Hz and at 2 Hz. The next bin is twice as high, so the first one is separated from it by its own frequency, 1 Hz, and a window of one cycle is enough: $Q = 1$. That is 8 samples for the 1 Hz bin and 4 samples for the 2 Hz bin. There is no window shape here, only the plain average of the products, as in chapter 04.

**The 2 Hz bin** turns a quarter turn per sample, so its probe is $1, -i, -1, i$. Its window fits twice in the second:

$$\text{first half: } \frac{1 - i - 1 + i}{4} = 0, \qquad \text{second half: } \frac{1 + i + 3 - i}{4} = 1.$$

Silence, then a wave. The value is 1 and not 2 because the other half of a real wave is in the phasor that turns the other way.

**The 1 Hz bin** turns an eighth of a turn per sample. Four samples later the probe points the opposite way: it is the same number times $-1$. So we can subtract the second half of $x$ from the first and use only four probes. The differences are $0, 2, 4, 2$:

$$\frac{0 + 2\,e^{-i\pi/4} + 4\,e^{-i\pi/2} + 2\,e^{-i3\pi/4}}{8} = \frac{-(4 + 2\sqrt2)\,i}{8} \approx -0.85\,i.$$

One number for the whole second. It says that something slow is there, and it can't say when.

**What the DFT says.** The DFT of the 8 samples also has a bin at 2 Hz, but its window is the full second. It averages the two halves, $(0 + 1)/2 = 0.5$: a wave of half the strength that seems to last all the time. If you cut the second in two to recover the timing, the lowest bin above 0 Hz is 2 Hz, and the slow wave has no bin. The CQT gives each frequency the window that suits it.

### The windows of a guitar

For real notes, we want bins closer than a semitone. This project uses 36 per octave, three per semitone. The next bin is then a factor of $2^{1/36} = 1.0194$ higher, a gap of 1.94 % of the frequency. One full turn of drift takes $1/0.0194 = 51.4$ cycles, so $Q = 51.4$, and the window lasts $51.4/f$ seconds:

| Note | Frequency | Window |
|---|---|---|
| E2, open low string | 82.4 Hz | 624 ms |
| A2 | 110 Hz | 468 ms |
| D3 | 146.8 Hz | 350 ms |
| G3 | 196 Hz | 262 ms |
| B3 | 246.9 Hz | 208 ms |
| E4, open high string | 329.6 Hz | 156 ms |
| E6, high string, fret 24 | 1318.5 Hz | 39 ms |

A strum takes about 100 ms from the first string to the last. The window of the low E is six times longer, so in that row the strum is a single event.

## The math

### Spacing and Q

Let $b$ be the number of bins per octave and $f_0$ the lowest frequency. Equal ratios mean

$$f_k = f_0 \cdot 2^{k/b}.$$

The distance to the next bin is $f_{k+1} - f_k = f_k\,(2^{1/b} - 1)$, always the same fraction of $f_k$. In engineering, Q is the *quality factor* of a filter, its center frequency divided by its width. A bin is a filter too: it lets through what is near $f_k$. Take the distance to the next bin as its width, and the frequency cancels:

$$Q = \frac{f_k}{f_{k+1} - f_k} = \frac{1}{2^{1/b} - 1}.$$

To get that width, the window must last about $1/(f_{k+1} - f_k)$ seconds, by the rule of chapter 06. That is $Q/f_k$ seconds, or $Q$ cycles. So Q is two things at once: how selective the bin is, and how many cycles it has to hear. In samples, with sample rate $f_s$, the window has

$$N_k = \frac{Q f_s}{f_k}.$$

For large $b$, $2^{1/b} = e^{\ln 2/b} \approx 1 + \ln2/b$, so $Q \approx b/\ln 2 = 1.44\,b$. Twice as many bins per octave cost twice the time.

### The transform

The bin $k$ at the time of sample $c$ is the average of chapter 04, with a window $w_k$ of $N_k$ samples centered on $c$:

$$X[k] = \frac{\sum_n w_k[n]\; x[c + n]\; e^{-i2\pi f_k n/f_s}}{\sum_n w_k[n]},$$

where $n$ counts samples from the center, so it is negative on the left half. Dividing by the sum of the window makes it a *weighted* average. Without the division, the low bins would add up more samples and read higher for the same loudness. With it, a wave of amplitude $A$ on a bin reads $A/2$, however long its window is. At 22 050 Hz, the window of E2 has 13 763 samples, and the one of the highest bin, at 10.6 kHz, has 107.

### Do neighbouring notes separate?

One full turn of drift is the least you can ask for. A window that fades at its ends needs more. Chapter 05 measured the main lobe of a Hann window: it reaches zero 2 DFT bins away from the center, and one DFT bin is $1/T$ for a window of $T$ seconds. Here $1/T = f_k/Q$ is exactly the distance to the next CQT bin. So on this ruler the main lobe reaches **two CQT bins** to each side, at every frequency and for every $b$.

The value of $b$ then decides how far a semitone is from that. This is what the bin one semitone above or below reads when only E2 sounds:

| Bins per octave | A semitone is | Window at E2 | Leak into the neighbouring note |
|---|---|---|---|
| 12 | 1 bin | 204 ms | −5 to −6 dB |
| 24 | 2 bins | 414 ms | −36 to −47 dB |
| 36 | 3 bins | 624 ms | −46 to −53 dB |
| 48 | 4 bins | 834 ms | −52 to −57 dB |

With 12 bins, a neighbour that isn't sounding reads half as strong as the real note. With 24 it is separated. The third bin buys something else: a string a little out of tune moves the peak towards the bin above or below its note, so we can see the direction.

### The fast version

The direct sum is slow because the low windows are long. This project computes 265 bins, from C2 up to 10.6 kHz, where the main lobe of the last one still fits below the Nyquist frequency. At 22 050 Hz they need 903 813 multiplications per frame, and half of them are spent on the lowest octave (exercise 5).

An FFT of the frame has most of that work done already, in the wrong bins. Can we get the CQT bins out of the DFT bins? It takes two steps: write the bin as a sum over DFT bins, and then find out that most of that sum can be left out. The first step takes most people two readings.

**From samples to DFT bins.** Take a frame $s[n]$ of $N$ samples, longer than every window, and count $n$ from its start, as the DFT does. The center of the window goes to the middle of the frame, $n = N/2$. Collect everything that multiplies the signal into one list, the **kernel** of the bin:

$$g_k[n] = \frac{w_k[n - N/2]\;e^{-i2\pi f_k (n - N/2)/f_s}}{\sum_m w_k[m]},$$

with zeros outside the window. The bin is then one plain sum over the frame:

$$X[k] = \sum_{n=0}^{N-1} g_k[n]\,s[n].$$

Now replace $s[n]$ by what the inverse DFT of chapter 04 says it is, a sum of phasors with the bins $S[j]$ of the frame as starting points:

$$X[k] = \sum_n g_k[n]\;\frac1N\sum_j S[j]\,e^{i2\pi jn/N}.$$

Both sums are finite, so we can add in the other order, over $n$ first. $S[j]$ doesn't depend on $n$ and comes out:

$$X[k] = \sum_j S[j]\,G_k[j], \qquad G_k[j] = \frac1N\sum_n g_k[n]\,e^{i2\pi jn/N}.$$

We call $G_k$ the **spectral kernel**. Its formula is that of the inverse DFT, with the kernel in the place where chapter 04 had the bins. Nothing here goes "back to sound": we only use that the recipe, and so the FFT, is the same. What matters is that $G_k$ doesn't depend on the sound, so we compute it once and keep it.

**Most of the sum is almost zero.** So far we have gained nothing: $G_k$ has $N$ values, more than the window had. But look at the right side of the first figure again. The spectrum of a windowed wave is a narrow peak and side lobes that fall away, and $G_k$ is that spectrum. We drop every value more than 60 dB below the peak, less than a thousandth of it: the dashed line in the figure. For the bin of E2, 28 values out of 32 768 are left.

These are the multiplications per frame, for all 265 bins:

| Method | Multiplications |
|---|---|
| Direct sum | 903 813 |
| Fast: one FFT of $N = 32\,768$, $\frac N2\log_2 N$ | 245 760 |
| Fast: the values that we kept | 182 326 |
| Fast: total | 428 086 |

The low bins, which were the expensive ones, are now the cheapest: a long wave has a narrow peak.

Judith Brown described the direct transform for music in 1991, and this method, with Miller Puckette, a year later.

## The code

One bin, straight from the definition. `center` is the sample in the middle of the window:

```python
def window_length(f, sr, q):
    return 2 * int(q * sr / f / 2) + 1  # odd, so that one sample is in the middle


def cqt_bin(x, center, f, sr, q):
    length = window_length(f, sr, q)
    n = np.arange(length) - length // 2
    w = hann(length)
    return np.sum(w * x[center + n] * np.exp(-2j * np.pi * f * n / sr)) / np.sum(w)
```

The spectral kernel puts the same products in the middle of an array as long as the FFT, and takes the inverse DFT, which in numpy already includes the $1/N$:

```python
def spectral_kernel(f, sr, q, n_fft):
    length = window_length(f, sr, q)
    n = np.arange(length) - length // 2
    w = hann(length)
    g = np.zeros(n_fft, dtype=complex)
    g[n_fft // 2 + n] = w * np.exp(-2j * np.pi * f * n / sr) / np.sum(w)
    return np.fft.ifft(g)
```

For a `frame` of `n_fft` samples around the same center, `np.sum(np.fft.fft(frame) * spectral_kernel(...))` equals `cqt_bin(...)` down to rounding. Both functions are in [`examples/constant_q.py`](examples/constant_q.py). The core has the complete versions in [`src/chordp/dsp/cqt.py`](https://github.com/urielsv/ChordP/blob/main/src/chordp/dsp/cqt.py): `cqt_direct` is a loop over the first function, and `cqt_kernel` keeps only the values above the threshold.

## Try it

**What does a window of 0.62 s do to rhythm?** An example strikes the low E string four times per second for two seconds, damping it before each new strike. Then it reads two bins of the CQT: E2, the first partial of the string, and E5, its eighth partial, with a window of 78 ms.

Before you run it, write down your prediction: in which of the two can you count the eight strikes, and what does the other one do?

```bash
uv run python docs/learn/08-constant-q-transform/examples/repeated_note.py
```

It writes `repeated-note.wav` with three parts of 2 s: the string, then a 440 Hz tone that gets as loud as the E2 bin says, and then the same tone following the E5 bin. The tone is there because small speakers can't play 82 Hz.

<details markdown="1">
<summary>What you hear, and why</summary>

The third part has eight separate notes. The second is one long note whose loudness wobbles. The figure shows the two bins, with a dotted line at each strike:

![Level of the two bins over two seconds. The E5 bin has eight sharp peaks, one just after each strike. The E2 bin stays high, with a few slow dips that are not at the strikes.](../../figures/08-constant-q-transform/cqt-repeated-note.png)

Every window of the E2 bin contains two or three strikes, and their waves add up in it. Each strike starts at another point of the cycle, so in some frames they help each other and in others they cancel. The deep dip near 1.4 s is a cancellation. The string was not quieter there.

The strikes are not lost. They are in the high partials of the same string, whose windows are short. A program that wants to know *which* note sounded reads the low bins, and one that wants to know *when* should look higher up.

</details>

To see the trade on a chord, open the debugger (`uv run python -m debugger`), go to the CQT spectrogram and change the bins per octave. The dotted lines mark where a window starts to hang over the edge of the clip.

## Side trips

You can skip these three. The exercises and the later chapters don't need them.

### Side trip: a chord shape is a picture you can slide

A barre chord is one shape for your hand. Hold the E shape at fret 1 and it is F major; slide it to fret 5 and it is A major. Every note went up by 4 semitones, a factor of $2^{4/12} = 1.26$, and so did every partial of every note.

On an axis in hertz, multiplying stretches the picture: a peak at 100 Hz moves 26 Hz and one at 1000 Hz moves 260 Hz. On a log axis, multiplying becomes adding. With 36 bins per octave each peak moves 12 bins, and the chord slides like your hand does:

![Two spectra of an F and an A barre chord with the same shape. In the STFT the peaks of the two chords drift apart as frequency grows. In the CQT the A chord is the F chord moved 12 bins to the right.](../../figures/08-constant-q-transform/cqt-chord-shape.png)

To measure how alike two spectra are we use their **correlation**. Subtract from each list its own average, scale both to length 1, and take the dot product. It is 1 when the two have the same shape, whatever their overall level, and near 0 when they have nothing in common. In the CQT, after sliding by 12 bins, it is 0.98. In the STFT the best slide we could find gives 0.60.

A single note has a fixed pattern too. Partial $n$ is at $n$ times the first one, so it is $36\log_2 n$ bins above it, whatever the note:

| Partial | Bins above the first | Semitones |
|---|---|---|
| 2 | 36 | 12 |
| 3 | 57 | 19 |
| 4 | 72 | 24 |
| 5 | 84 | 28 |
| 6 | 93 | 31 |
| 8 | 108 | 36 |

Finding a note becomes finding one known pattern at an unknown position. This was the reason for the transform. Brown's 1991 paper opens with this pattern, drawn on a log axis, and says that recognizing a note or an instrument turns into recognizing a pattern. She first tried to redraw an FFT on a log axis, and met the problem of our first table: too little information in the bass and too much in the treble.

The slide is not perfect on a real guitar. The stiffness of [chapter 07](../07-string-physics-and-karplus-strong/README.md) sharpens the high partials, by more when the string is shorter, and each string decays at its own speed. The pattern bends a little, and how it bends says something about which string you played.

### Side trip: the filter bank in your ear

Inside the inner ear, the cochlea, runs a membrane about 35 mm long. High notes shake it most near the entrance and low notes near the far end. Each place on it answers to a band of frequencies, so it is a bank of filters. It is often said that the ear works like a constant-Q transform. How true is that?

Donald Greenwood fitted a formula to where each frequency lands. With $x$ the distance from the far end as a fraction of the length, $f = 165.4\,(10^{2.1x} - 0.88)$. Without the 0.88 this would be a log axis with 5 mm per octave everywhere. With it, the octave from 4 to 8 kHz gets 4.9 mm, but the one from E2 to E3 only 2.2 mm. **The ear is a log axis for high notes, and gets closer to an even spacing in hertz in the bass.**

The width of its filters tells the same story. It has been measured by asking people to detect a tone in noise with a gap around the tone, and finding how wide the gap must be before the noise stops hiding it. Glasberg and Moore fitted those results in 1990 with a straight line, in Hz:

$$\text{width} = 24.7 + 0.108 f.$$

This width is an **equivalent rectangular bandwidth** (ERB). A real filter has sloping sides, so we ask how wide a box of the same height would have to be to let through the same amount of noise. We can ask it of our bins too: with a Hann window, a bin is as wide as a box of 1.5 DFT bins. The figure compares the three on that measure.

![Filter width against frequency, both on log axes. The STFT is a flat line at 16 Hz. The CQT is a straight rising line, always below the dotted line of one semitone. The ear's curve is above all of them; it is nearly flat in the bass and rises parallel to the CQT above about E5.](../../figures/08-constant-q-transform/cqt-ear-bandwidth.png)

For high notes the second term wins, the width is a fixed fraction of the frequency, and Q is constant, near 9. In the bass the 24.7 Hz wins and the ear behaves more like an STFT. At E2 its Q is only 2.5.

The other thing to see is that the ear's filters are *wide*, more than a semitone everywhere. Two notes a semitone apart always share a filter. So how can you tune a string to a few cents? Because one note alone is a different question. The width of a filter limits how close two simultaneous notes can be, not how precisely you can place one. (In a plain DFT, too, the peak of a single clean wave can be located far more finely than one bin.)

**Hear it.** The side trip about beats in chapter 02 has the rule of Plomp and Levelt: two plain tones sound worst about a quarter of a *critical bandwidth* apart, and smooth again a full one apart. The critical bandwidth is an older measure of the same filters. It comes out wider than the ERB, about 100 Hz everywhere below 500 Hz. So the rule is about hertz, and the same interval changes character along the neck. Take a major third, the interval that makes a chord major, 4 semitones:

| Third | Difference | ERB there | Difference in critical bandwidths |
|---|---|---|---|
| E2 and G♯2 | 21 Hz | 35 Hz | 0.21 |
| E3 and G♯3 | 43 Hz | 45 Hz | 0.43 |
| E4 and G♯4 | 86 Hz | 65 Hz | 0.86 |

The first pair is close to the worst distance, and the last is almost a full bandwidth apart.

```bash
uv run python docs/learn/08-constant-q-transform/examples/low_thirds.py
```

Use headphones; small speakers can't play the first pair. By the rule it should buzz, and the last one should sound like two calm notes, though both are the same interval. Now look at your open E chord: E2, B2, E3, G♯3, B3, E4. The low strings are a fifth and an octave apart, and the third arrives only on the G string.

How solid is this? That the ear has filters which widen with frequency is well established. The exact numbers are averages over listeners at moderate loudness, and the fit is normally used from 100 Hz up, so E2 is just outside it. How rough an interval *should* sound in music is also a matter of taste and habit.

You will meet the same idea under another name in speech recognition: the **mel scale**, built from experiments on what people judge to be equal steps of pitch. It is also nearly even in hertz for low notes and logarithmic for high ones. It is a good axis for voices. For us it would be a bad one, because on it a chord shape changes as it slides.

### Side trip: the same wave, stretched

All the kernels in the first figure are one shape, a Hann bump over 51.4 cycles, stretched to different lengths. A family made by stretching one small wave is called a family of **wavelets**, and the CQT is a close relative of the *wavelet transform*. Both were being tried on music in the late 1980s: the first page of Brown and Puckette's paper cites the "wavelet transform" that a music group in Marseille had proposed in 1988, in an article by Richard Kronland-Martinet.

Building everything from one shape has a consequence that an STFT can't have. Play a recording at double speed, so $y(t) = x(2t)$. We know that it sounds an octave higher and lasts half as long. What happens to its CQT?

In continuous time, let $w$ be the window drawn from $-\tfrac12$ to $\tfrac12$, with area 1. For frequency $f$ it lasts $Q/f$, so the transform at time $t$ is

$$X(t, f) = \frac fQ \int x(t + \tau)\, w\!\left(\frac{f\tau}{Q}\right) e^{-i2\pi f\tau}\,d\tau.$$

Write it for $y$, one octave higher:

$$Y(t, 2f) = \frac{2f}Q \int x(2t + 2\tau)\, w\!\left(\frac{2f\tau}{Q}\right) e^{-i2\pi\, 2f\tau}\,d\tau.$$

Every $\tau$ comes with a 2. Substitute $u = 2\tau$, so $d\tau = du/2$:

$$Y(t, 2f) = \frac{f}Q \int x(2t + u)\, w\!\left(\frac{fu}{Q}\right) e^{-i2\pi fu}\,du = X(2t, f).$$

The CQT of the fast recording is the *same picture*, moved up one octave and squeezed to half its length, with nothing else changed. We checked it on a synthetic chord at two speeds: the two CQTs differ by up to 0.33 % of the largest value, because in samples the windows have to be rounded to whole lengths. The substitution fails for the STFT, because its window doesn't depend on $f$ and keeps its length while the sound shrinks.

Where do the relatives part? Many wavelet transforms use very few cycles, close to our example by hand with $Q = 1$: one bin per octave. That locates a click or an edge very well and is useless for telling E from F. Music needs a Q of 17 or more, and then the fast algorithms made for wavelets of low Q don't fit.

## Exercises

**1.** Add a third bin to the example by hand, at 4 Hz, with $Q = 1$. How many samples does its window have? Compute its four values for $x = 1, 1, 1, 1, 1, -1, -3, -1$. The signal has no 4 Hz wave, so why are they not all 0?

<details markdown="1">
<summary>Solution to exercise 1</summary>

The window has $1 \cdot 8/4 = 2$ samples, and the probe makes half a turn per sample: $1, -1$. The four values are half the differences of each pair:

$$\frac{1-1}2 = 0, \quad \frac{1-1}2 = 0, \quad \frac{1+1}2 = 1, \quad \frac{-3+1}2 = -1.$$

With $Q = 1$ the bin is as wide as its distance to the next one, so the 2 Hz wave of the second half leaks into it. Any change from one sample to the next does. Here is the trade in its extreme form: this bin says exactly when something happened, and almost nothing about what.

</details>

**2.** (a) Seven-string guitars add a low B1, at 61.7 Hz. How long is its window with 36 bins per octave? (b) You want the window of E2 to last at most 250 ms. What is the largest whole number of bins per octave? Use the table in [the math](#do-neighbouring-notes-separate) to say what you lose.

<details markdown="1">
<summary>Solution to exercise 2</summary>

(a) $51.4/61.7 = 0.83$ s.

(b) The window holds $Q = 0.25 \cdot 82.4 = 20.6$ cycles. From $Q = 1/(2^{1/b} - 1)$, $2^{1/b} = 1 + 1/20.6 = 1.0485$, so $b = 1/\log_2 1.0485 = 14.6$. The largest whole number is 14. The approximation $b \approx Q\ln 2 = 14.3$ leads to the same answer.

At 14 bins per octave a semitone is 1.2 bins, inside the main lobe, which reaches 2. When E2 sounds, the bin at F2 reads high too, and you can't tell if somebody is playing it. A quarter of a second is too short to separate the two lowest notes of the guitar with this window. The limit comes from the notes and not from our transform.

</details>

**3.** A CQT with 36 bins per octave starts at C2 (bin 0). In one frame it has peaks at bins 33, 42, 69, 78, 90, 99, 105 and 114. Which two notes sound? Name their strings if both are played as low on the neck as possible.

<details markdown="1">
<summary>Solution to exercise 3</summary>

The pattern of one note is 0, 36, 57, 72. From 33 it gives 33, 69, 90, 105, all in the list. What remains is 42, 78, 99, 114, the same pattern from 42.

Three bins are a semitone. Bin 33 is 11 semitones above C2, which is B2: the A string at fret 2. Bin 42 is 14 semitones above C2, D3: the open D string.

Here the two patterns don't touch. Play B2 with B3 and every partial of the upper note falls on one of the lower note. Then subtracting patterns is not enough, and chapter 11 is about that.

</details>

**4.** (Python.) This clip has two notes between C2 and B2, one semitone apart, with different strengths. Write `cqt_bin` yourself, compute the 36 bins of that octave in the middle of the clip, and find the notes. Then do it again with 12 bins per octave. What do you see?

```python
import numpy as np

rng = np.random.default_rng(51)
sr, t = 22050, np.arange(22050) / 22050
note = rng.integers(0, 11)  # semitones above C2
strengths = rng.uniform(0.3, 1.0, size=2)
c2 = 440 * 2 ** (-33 / 12)
f1, f2 = c2 * 2 ** (note / 12), c2 * 2 ** ((note + 1) / 12)
x = strengths[0] * np.cos(2 * np.pi * f1 * t)
x += strengths[1] * np.cos(2 * np.pi * f2 * t)
```

<details markdown="1">
<summary>Solution to exercise 4</summary>

With `cqt_bin` as in [the code](#the-code), and `hann(n)` as `0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)`:

```python
for b in (36, 12):
    q = 1 / (2 ** (1 / b) - 1)
    levels = [abs(cqt_bin(x, 11025, c2 * 2 ** (k / b), sr, q)) for k in range(b)]
    print(b, np.round(levels, 2))
print(note, strengths / 2)  # the answer
```

With 36 bins there are two clean peaks, 0.26 at bin 12 and 0.24 at bin 15: E2 and F2, with half of each strength, and zeros a few bins away. (The bins next to each peak read half of it, as the main lobe says.)

With 12 bins, the bins around them read 0.13, 0.15, 0.11 and 0.12. Four semitones light up almost equally, and none of them shows the right strength. The two waves share every one of those windows, and in the middle of the clip they happen to be partly against each other.

</details>

**5.** (a) Show that the direct method needs about $N_0\,(Q + 1)$ multiplications per frame, where $N_0$ is the longest window. (b) What fraction of them is in the lowest octave? (c) Add one more octave in the bass, starting at C1. By what factor does the cost of the direct method grow? And the cost of the fast one, whose FFT must hold the longest window?

<details markdown="1">
<summary>Solution to exercise 5</summary>

(a) Each window is shorter than the one before by a factor $r = 2^{-1/b}$, so the lengths are a geometric series, $N_0(1 + r + r^2 + \dots) = N_0/(1 - r)$ if we let it run forever. And $1/(1 - 2^{-1/b}) = 2^{1/b}/(2^{1/b} - 1) = Q + 1$. With $N_0 = 17\,341$ at C2, this gives 909 000. The exact sum is 903 813, a little less because the bins stop below the Nyquist frequency.

(b) Half. The bins from the second octave up are the same series starting at $N_0/2$.

(c) The new octave costs as much as all the others together, so the direct method doubles.

The fast one doubles too. Its FFT has to be twice as long, 65 536 samples. Each old kernel is as wide in hertz as before, but the bins of the longer FFT are twice as fine, so it keeps twice as many values. The count goes from 428 000 to 890 000, against 1 813 000 for the direct method.

So both pay for the longest window in every octave. The way out is to notice that a low octave has no high frequencies in it, and needs far fewer samples per second. librosa does that, as you will see [below](#in-this-project).

</details>

**6.** Someone plays a record made for 33⅓ turns per minute at 45. By how many bins does its CQT move, with 36 per octave? How long does a 3 minute song last? Could you correct the pitch by sliding the picture back, and what would still be wrong?

<details markdown="1">
<summary>Solution to exercise 6</summary>

The speed ratio is $45/33.33 = 1.35$, and $36\log_2 1.35 = 15.6$ bins, a little more than 5 semitones. The song lasts $180/1.35 = 133$ s.

The bins still read the same values, only at another place and time. A wave of frequency $f$ now has frequency $1.35 f$, and the window of the bin there is 1.35 times shorter. So it holds the same number of cycles, and the same piece of the song, as the old bin did. The whole CQT moves up and is squeezed in time by the same factor. (More on this in the side trip about the stretched wave, with the integral.) Sliding the picture down by 15.6 bins puts the notes back, but the song still runs 1.35 times too fast. Pitch and duration are separate directions in this picture, and changing one without the other is what a pitch shifter does.

</details>

**7.** The ear widens its filters in the bass by adding a constant to a fixed fraction of $f$. Do the same: replace the width $f/Q$ by $f/Q + \gamma$, so that the window lasts $1/(f/Q + \gamma)$ seconds. With $Q = 51.4$, choose $\gamma$ to make the window of E2 last 250 ms. What happens to the window of E5? Is this transform still constant-Q, and does a chord shape still slide?

<details markdown="1">
<summary>Solution to exercise 7</summary>

We need $82.4/51.4 + \gamma = 1/0.25 = 4$ Hz, so $\gamma = 2.4$ Hz.

At E5, $f/Q = 12.8$ Hz, and the window goes from 78 ms to $1/15.2 = 66$ ms. The constant matters less and less as $f$ grows.

The window of E2 now holds 20.6 cycles and the one of E5 holds 43, so Q is not constant. This is called a **variable-Q transform**, and librosa has it as [`librosa.vqt`](https://librosa.org/doc/latest/api/generated/librosa.vqt.html), which adds the same $\gamma$ in hertz. Its $Q$ is 1 % above ours, so its window at E2 lasts 251 ms. The centers of the bins haven't moved, so the peaks of a chord still slide by a fixed number of bins, but the peaks get wider in the bass. As in exercise 2, what you gain in time you lose in telling E2 from F2.

</details>

## In this project

**Three implementations, one interface.** `Cqt` is a Protocol, as `Stft` is ([ADR 0002](../../adr/0002-stages-are-protocols-injected-by-the-caller.md)). `cqt_direct` is the definition, and the tests compare the others with it. `cqt_kernel` is what the debugger uses. The [librosa adapter](https://github.com/urielsv/ChordP/blob/main/reference/librosa_cqt.py) is the oracle.

Choices, with their alternatives:

- **36 bins per octave.** librosa's default is 12, which can't separate semitones with our Q (see the table). The cost is the window of 624 ms.
- **The lowest bin is C2,** below the low E, so that a dropped tuning still fits.
- **Which bins exist.** By default the top bin is the last one whose whole main lobe is below the Nyquist frequency: 265 bins with Hann at 22 050 Hz, up to 10.6 kHz. Two more centers would fit below it. A real wave at $f$ also has a half that turns backwards, and sampling puts that mirror image at $f_s - f$, just above the Nyquist frequency when $f$ is just below. In those two bins the wave and its image both fall in the main lobe, and the level of a steady tone swings by more than 50 %. Blackman has a wider lobe and gets 264.
- **A weighted average.** `librosa.cqt` by default multiplies each bin by $\sqrt{N_k}$, which gives noise the same level in all bins. We keep the amplitude readable instead: a wave of amplitude $A$ reads $A/2$, within 0.3 % for Hann. The rectangular window has high side lobes that catch the mirror image, and its last bins are up to 10 % off.
- **Zeros outside the clip.** The first frame of a steady E2 reads half its level, and the right level comes after 0.31 s, half a window.
- **A threshold of 60 dB.** Values of the spectral kernel below 0.001 of its peak are dropped. That keeps 2.1 % of them, with an error of 0.0011 of the largest value on a chord. At 0.0001 we keep 4.5 % for an error of 0.00011, and at 0.01, 1.0 % for 0.0045. At 0 the fast version equals the direct one to $10^{-14}$.

**Speed.** On 2 s of sound with a hop of 512, the direct version takes 126 ms, the fast one 21 ms and librosa 19 ms. With a hop of 64 they take 844, 176 and 44 ms. The first call of the fast version costs about 100 ms more, to build the kernels, which are then kept for the last two configurations.

**Why librosa's numbers differ.** librosa also uses spectral kernels, but one octave at a time. It computes the top octave, removes the upper half of the spectrum with a low-pass filter, and keeps every second sample. In samples, the windows of the next octave down are now as long as those of the first, so it can use the same short kernels again, and again below that. This is **recursive downsampling**. Brown's paper describes an earlier version of it, used at Stanford.

It is fast, and it moves things a little. After six halvings the samples are 2.9 ms apart, and each low window is centered and rounded on that coarse grid. On our chord the two transforms differ by up to 0.6 % of the largest value. Two checks show that this is the cause:

- With a hop of 511 samples librosa can't halve anything, because an odd hop has no half. The difference on the chord falls to 0.02 %.
- What is left has two sources: librosa's window starts one sample later, so the value that ours has at the start sits at the far end of its window, and it drops the part of each kernel that turns backwards. A test version that imitates both agrees with librosa to $10^{-6}$ with all four windows.

![Our CQT, librosa's, and their difference. The first two panels look the same. The difference is some 45 dB or more below the peak.](../../figures/08-constant-q-transform/cqt-ab.png)

One difference is not in these numbers, because the adapter removes it. librosa measures the width of a bin from its two neighbours and not only from the next one:

$$Q_\text{librosa} = \frac{f_{k+1} + f_{k-1}}{f_{k+1} - f_{k-1}} = \frac{2^{2/b} + 1}{2^{2/b} - 1},$$

which is 51.94 for 36 bins per octave, 1 % more than our 51.44. `librosa.cqt` has a parameter that scales the length of all the windows, `filter_scale`, and the adapter sets it to the ratio of the two. If you call `librosa.cqt` yourself, its windows are 1 % longer than ours.

So our tolerance against librosa is 0.02 for the windows that fade out and 0.08 for the rectangular one, and $10^{-6}$ for the version that imitates it. The tests are in [`tests/test_cqt.py`](https://github.com/urielsv/ChordP/blob/main/tests/test_cqt.py).

**In the debugger** there are three panels: the spectrogram, the A/B view and a waterfall, which follows the zoom of the others.

![A 3D landscape of the C major chord: time to the right, notes in depth, level as height. Each partial is a ridge that slopes down as the string decays.](../../figures/08-constant-q-transform/cqt-waterfall.png)

Their [feature flags](../00-how-to-use-this-repo/README.md#the-debugger-and-its-feature-flags):

| URL key | What it sets | Values (default first) |
|---|---|---|
| `show-cqt`, `show-cqt-ab`, `show-cqt-waterfall` | Whether the panel is shown | `on`, `off` |
| `cqt-impl`, `cqt-waterfall-impl` | CQT of the spectrogram and of the waterfall | `kernel`, `direct`, `librosa` |
| `cqt-ab-a`, `cqt-ab-b` | The two CQTs of the A/B view | A: `kernel`, `direct`, `librosa`. B: `librosa`, `kernel`, `direct` |
| `cqt-bins`, `cqt-ab-bins`, `cqt-waterfall-bins` | Bins per octave of each view | `36`, `12`, `24`, `48` |

The CQT panels use the hop of the page, but at least 64 samples.

**Figures.** They are built in [`debugger/figures/cqt.py`](https://github.com/urielsv/ChordP/blob/main/debugger/figures/cqt.py), and these commands write them to `docs/figures/08-constant-q-transform/`:

```bash
uv run python -m debugger.export cqt-kernels
uv run python -m debugger.export cqt-vs-stft        # --seed 1: other phases
uv run python -m debugger.export cqt-repeated-note  # --seed 1: another wobble
uv run python -m debugger.export cqt-chord-shape
uv run python -m debugger.export cqt-ear-bandwidth
uv run python -m debugger.export cqt-ab
uv run python -m debugger.export cqt-waterfall
uv run pytest docs/learn/08-constant-q-transform
```

## What goes wrong

- **Reading a time from a low bin.** The E2 row starts to rise 0.3 s before the string is struck, because the window already reaches it. Take times from higher bins.
- **Asking for more bins to get a sharper picture.** 48 bins per octave do give thinner lines, and make the window of E2 0.83 s long. If notes change faster than that, the picture gets worse.
- **Trusting the edges.** In the first and last 0.3 s the low bins average real sound with zeros and read low.
- **Comparing levels with librosa's.** Its default multiplies each bin by $\sqrt{N_k}$, about 11 times more at E2 than at the top bin. Pass `scale=False` or divide.
- **Reading a hop as a resolution.** A smaller hop gives more frames per second, but neighbouring frames of a low bin share nearly all their samples.
- **Inverting it.** An STFT can be turned back into sound. This CQT can't, exactly: the highest windows have 107 samples and the hop is 512, so most samples are never seen by the high bins.

## Summary

- Notes are equal ratios, so a transform for music spaces its bins by equal ratios: $f_k = f_0\,2^{k/b}$.
- Separating two notes takes a fixed number of cycles, not a fixed time. That number is $Q = 1/(2^{1/b} - 1)$, 51.4 for 36 bins per octave.
- The window lasts $Q/f$ seconds: 624 ms at E2, 39 ms at E6. Low notes are precise in frequency and vague in time.
- On this axis a note, or a whole chord shape, is a fixed pattern that slides.
- An FFT and a few kept values per bin give the same transform for less than half of the multiplications.

The CQT can say that a low E is sounding, but not when it was struck. Finding that instant needs short windows and another question, not "which note?" but "what changed?", and it is the subject of chapter 09.

## Where to go next

Start here:

- *Video, 15 min.* This Unravels, [Fast Fourier Transform and Constant Q Explanation](https://www.youtube.com/watch?v=Cl-m4X3rwac). Goes from samples to the DFT as a matrix, then windows, and ends with the constant-Q transform.
- *Notebook.* Müller, FMP Notebooks, [Log-Frequency Spectrogram and Chromagram](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C3/C3S1_SpecLogFreq-Chromagram.html). The other way to get a note axis: keep the STFT and add its bins into semitones. It shows on a piano scale what goes missing in the bass.
- *Video, 1 min.* [Basilar Membrane Motion 4 Bach's Tocata & Fugue](https://www.youtube.com/watch?v=nEt25kwLIdU). An animation that its page credits to the Howard Hughes Medical Institute, of the membrane of the second side trip, moving to music.

Going deeper:

- *Video, 34 min.* Artem Kirsanov, [Wavelets: a mathematical microscope](https://www.youtube.com/watch?v=jnxqHcObNK4), 2022. Builds the wavelet transform from the trade between time and frequency.
- *Video, 31 min.* Valerio Velardo, [Mel Spectrograms Explained Easily](https://www.youtube.com/watch?v=9GHCiiDLHQ4). What the mel scale is and how its filters are made.
- *Book, free online.* Smith and Abel, *Bark and ERB Bilinear Transforms*, [Equivalent Rectangular Bandwidth](https://ccrma.stanford.edu/~jos/bbt/Equivalent_Rectangular_Bandwidth.html). The formula for the ear's filters, drawn next to the older critical bandwidth and its rule of thumb of 100 Hz below 500 Hz.
- *Reference page.* Handbook for Acoustic Ecology, [Consonance](https://www.sfu.ca/sonic-studio-webdav/cmns/Handbook/Consonance.html). The curve of Plomp and Levelt, and what it predicts for the intervals of the scale.
- *Paper.* Schörkhuber and Klapuri, [Constant-Q transform toolbox for music processing](https://doi.org/10.5281/zenodo.849741), 2010 (free). The recursive downsampling that librosa uses, with a transform that can be inverted approximately.

Original source:

- *Paper.* Brown, [Calculation of a constant Q spectral transform](https://doi.org/10.1121/1.400476), JASA, 1991 (paywalled; [free scan at Columbia](https://www.ee.columbia.edu/~dpwe/papers/Brown91-cqt.pdf)). The direct transform, on violin, piano and flute, with 24 bins per octave. Its introduction is easy to follow after this chapter.
- *Paper.* Brown and Puckette, [An efficient algorithm for the calculation of a constant Q transform](https://doi.org/10.1121/1.404385), JASA, 1992 (paywalled; [archived copy from the author's page](https://web.archive.org/web/20160304022524/http://academics.wellesley.edu/Physics/brown/pubs/effalgV92P2698-P2701.pdf)). The spectral kernels, in four pages. It writes our swap of sums as Parseval's equation, with a complex conjugate.
- *Paper.* Glasberg and Moore, [Derivation of auditory filter shapes from notched-noise data](https://doi.org/10.1016/0378-5955(90)90170-T), Hearing Research, 1990 (paywalled). The experiments behind the width of the ear's filters.
- *Paper.* Greenwood, [A cochlear frequency-position function for several species—29 years later](https://doi.org/10.1121/1.399052), JASA, 1990 (paywalled). The map from place to frequency. The [formula with its human constants](https://en.wikipedia.org/wiki/Greenwood_function) is on Wikipedia.
