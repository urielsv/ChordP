# 04. The DFT, the FFT and phasors

Play the open A and D strings together. You hear two notes, but the air at your ear has only one pressure at a time, and a recording keeps only one number per instant. The two notes were added into a single list of numbers. How do you get them back out?

This chapter builds the tool that does it, the **discrete Fourier transform** (DFT). Everything after it in the book, from spectrograms to finding the notes of a chord, starts from its output.

## Before you start

You need [chapter 03](../03-sampling-and-aliasing/README.md): the sample rate $f_s$, the Nyquist frequency $f_s/2$, and why two frequencies can have the same samples. You don't need complex numbers. This chapter introduces the little it uses.

After this chapter you can:

- explain why multiplying two waves and averaging tells you whether they have the same frequency;
- compute the DFT of 4 samples by hand;
- read a frequency, an amplitude and a phase from the output of a DFT;
- write a DFT in Python and use it to find the waves hidden in a signal;
- split a DFT into two smaller ones, and say why that makes the fast version fast.

## The idea

To find out whether a signal contains a 3 Hz wave, multiply it by a 3 Hz wave of your own and take the average of the product. We call the wave you bring the **probe**.

The figure does this to a signal that is a plain 3 Hz wave, with three different probes. The top row shows the signal and the probe, and the bottom row their product. Compare the area above zero with the area below.

![Top row: a 3 Hz signal drawn with three probes: 3 Hz, 5 Hz, and 3 Hz shifted by a quarter turn. Bottom row: the three products. The first never goes below zero and averages 0.5. The other two have equal areas above and below zero and average 0.](../../figures/04-dft-fft-and-phasors/wave-product.png)

**Same frequency (left).** Signal and probe are positive together and negative together, so the product never goes below zero. Its average is 0.5.

**Another frequency (middle).** The two waves drift in and out of step. The moments in which they agree and those in which they disagree cancel exactly, and the average is 0.

**The same frequency, a quarter turn late (right).** The average is 0 again, although the frequency is right. This is a problem. When you record a guitar you don't choose where in its turn each wave is when the recording starts. That starting point is called the **phase** of the wave, and a single probe can miss a wave completely because of it.

The repair is to use two probes of each frequency, a cosine and a sine, which is a cosine a quarter turn late. When the signal is out of step with one of them, it is in step with the other. Each frequency then gives two averages. Draw them as the two coordinates of a point, and the point says everything about that wave: its distance from the origin depends only on how strong the wave is, and its direction only on the phase.

A signal made of many waves needs nothing new. The average of a sum is the sum of the averages, so each wave answers to its own pair of probes and stays silent for the others. The DFT is this measurement, repeated for a whole list of frequencies.

## An example by hand

### With an integral

First the left and middle columns of the figure, as integrals over one second. The average over one second is the integral itself. The step that makes them easy is the identity that turns a product of cosines into a sum:

$$\cos a \cos b = \tfrac12\cos(a-b) + \tfrac12\cos(a+b).$$

With the 5 Hz probe:

$$\int_0^1 \cos(2\pi\, 3t)\cos(2\pi\, 5t)\,dt = \int_0^1 \tfrac12\cos(2\pi\, 2t) + \tfrac12\cos(2\pi\, 8t)\,dt = 0.$$

Multiplying a 3 Hz wave by a 5 Hz wave gives two new waves, one at the *difference*, 2 Hz, and one at the *sum*, 8 Hz. Both complete a whole number of turns in one second, so each has as much area above zero as below.

With the 3 Hz probe, the difference is 0 Hz:

$$\int_0^1 \cos(2\pi\, 3t)\cos(2\pi\, 3t)\,dt = \int_0^1 \tfrac12\cos(0) + \tfrac12\cos(2\pi\, 6t)\,dt = \tfrac12.$$

A wave of 0 Hz doesn't oscillate. It is a constant, and a constant is the only thing that survives the average. That is the whole detector: **multiplying by the probe moves the matching wave to 0 Hz, and averaging removes everything that is not at 0 Hz.**

### With samples

A computer has samples, not a function, so the integral becomes a sum: multiply sample by sample, add, and divide by the number of samples. You know this as the approximation of an integral by rectangles. Here it is better than an approximation. With 16 samples in the second, the two averages above come out as exactly 0.5 and 0.

With 8 samples, the 5 Hz probe gives 0.5 instead of 0. That is chapter 03 again: at $f_s = 8$ Hz, the samples of a 5 Hz cosine are those of a 3 Hz one. The sum is exact only while signal and probe stay below the Nyquist frequency.

### A DFT of four samples

Now the full measurement, on the smallest signal that shows it. Someone recorded four samples in one second:

$$x = 3,\ 3,\ -1,\ -1.$$

Which waves is it made of? With $f_s = 4$ Hz, the Nyquist frequency is 2 Hz, so we probe at 0, 1 and 2 Hz. We use whole numbers of turns because those are the waves that average to exactly zero over the recording. In four samples, a 1 Hz probe advances a quarter of a turn per sample and a 2 Hz probe half a turn, so all their values are $0$, $1$ or $-1$:

| Probe | Its four values | Products with $x$ | Average |
|---|---|---|---|
| 0 Hz, cosine | 1, 1, 1, 1 | 3, 3, −1, −1 | **1** |
| 1 Hz, cosine | 1, 0, −1, 0 | 3, 0, 1, 0 | **1** |
| 1 Hz, sine | 0, 1, 0, −1 | 0, 3, 0, 1 | **1** |
| 2 Hz, cosine | 1, −1, 1, −1 | 3, −3, −1, 1 | **0** |

The sines at 0 Hz and 2 Hz are left out: all their samples are 0.

Read the averages back as waves. The 0 Hz row says that the samples sit around a level of 1. The 1 Hz rows say that there is a 1 Hz wave, with a cosine part and a sine part. The average of a matching pair is only *half* the amplitude, as the integral showed, so both parts have amplitude 2. At 2 Hz there is nothing. So:

$$x[n] = 1 + 2\cos\!\left(2\pi\frac n4\right) + 2\sin\!\left(2\pi\frac n4\right), \qquad n = 0, 1, 2, 3.$$

Put in $n = 0$ and $n = 1$ and you get 3 and 3. The averages hold everything that was in the samples.

The cosine and the sine are two parts of one single wave. The point with coordinates $(1, 1)$ is at distance $\sqrt2$ from the origin, half the amplitude again, so the wave has amplitude $2\sqrt2 \approx 2.83$. It points at 45°, an eighth of a turn. That is the phase: the wave reaches its maximum an eighth of a turn after the first sample.

## The math

The table works, but it treats the cosine and the sine as two separate measurements that we join at the end. Complex numbers do the two at once. This is the part that usually needs two readings, and it pays off: after it, every fact about the DFT becomes a fact about points turning on a circle.

### Complex numbers, only what we need

*Chapter 02 will teach this at its own pace. Until it exists, this section is enough.*

A **complex number** $a + bi$ is a point in the plane: $a$, its **real part**, is the horizontal coordinate, and $b$, its **imaginary part**, the vertical one. You add two of them coordinate by coordinate, so the average of many is their center of mass. The **length** $|a+bi| = \sqrt{a^2+b^2}$ is the distance to the origin, and the angle is measured from the horizontal axis.

What makes them more than points is multiplication. It is ordinary algebra with one extra rule, $i^2 = -1$. See what multiplying by $i$ does:

$$i\,(a + bi) = -b + ai.$$

The point $(a, b)$ went to $(-b, a)$: the same length, a quarter turn counterclockwise. **Multiplying by $i$ is a quarter turn.** Do it twice and you have half a turn, which is the change of sign that $i^2 = -1$ asks for.

To turn by any other angle we use the exponential, and calculus says why. Let a point move with position $z(\theta) = e^{i\theta}$. Its velocity is

$$z'(\theta) = i\,e^{i\theta} = i\,z(\theta),$$

the position after a quarter turn. So the point always moves at a right angle to the line that joins it to the origin, and never gets closer or farther. That is motion in a circle. It starts at $e^0 = 1$, so the radius is 1, the speed is also 1, and after a "time" $\theta$ it has traveled an arc of length $\theta$, which is an angle of $\theta$ radians. The coordinates of that point are the cosine and the sine:

$$e^{i\theta} = \cos\theta + i\sin\theta.$$

This is **Euler's formula**. We call a point that turns on this circle a **phasor**. Multiply it by a number $a$, and it starts from $a$ and turns on a circle of radius $|a|$. We call that a phasor too. Two facts about phasors do all the work below:

- **Multiplying by $e^{i\theta}$ turns a point by the angle $\theta$** and keeps its length, because $e^{i\theta}e^{i\varphi} = e^{i(\theta+\varphi)}$: angles add. A minus sign, $e^{-i\theta}$, turns it clockwise. We call that *backwards*.
- **A cosine is two phasors that turn in opposite directions,** each of length ½:

$$\cos\theta = \tfrac12 e^{i\theta} + \tfrac12 e^{-i\theta}.$$

In the figure, the two phasors are mirror images at every moment. Their vertical parts cancel, and their sum slides along the real axis as a cosine.

![Two arrows of length one half in the complex plane, one above the real axis and one below at the same angle. Their sum is an arrow on the real axis.](../../figures/04-dft-fft-and-phasors/two-phasors.png)

This is what a negative frequency is: a phasor that turns backwards. Every real wave holds one of each, in equal parts.

### The same example with symbols

Call $N$ the number of samples, $x[n]$ the sample number $n$, counted from 0, and $k$ the number of turns that the probe makes in the whole recording. At sample $n$ the probe has made $kn/N$ turns, an angle of $2\pi kn/N$. The cosine probe and the sine probe become one phasor, and the DFT is the sum of its products with the samples:

$$X[k] = \sum_{n=0}^{N-1} x[n]\, e^{-i 2\pi k n / N}.$$

This is the usual definition, and it holds two conventions. There is no division by $N$, so $X[k]/N$ is the average. And the exponent has a minus sign, so the imaginary part of $X[k]$ is *minus* the sum for the sine probe. The reason for the sign comes in a moment.

For our four samples and $k = 1$, the phasor turns backwards a quarter turn per sample: $1, -i, -1, i$. So

$$X[1] = 3\cdot 1 + 3\cdot(-i) + (-1)(-1) + (-1)\,i = 4 - 4i,$$

and $X[1]/4 = 1 - i$. Those are the averages 1 and 1 of the table, the second with its sign changed.

In the figure, each blue point is a sample after the phasor has turned it, and the red cross is the average, $X[k]/N$. Look at which way sample 1 has turned in each panel.

![Four panels for k = 0 to 3. The four samples appear as points in the complex plane, with their center of mass at 1, at 1 − i, at 0 and at 1 + i.](../../figures/04-dft-fft-and-phasors/dft-by-hand.png)

At $k = 0$ nothing turns, and the cross is the plain average. At $k = 2$ the four points balance around the origin. The panel $k = 3$ is new, and it is the mirror image of $k = 1$. Three quarters of a turn backwards is one quarter forwards, so $k = 3$ is really $k = -1$, the backwards half of the same 1 Hz wave. The full result is $X = 4,\ 4-4i,\ 0,\ 4+4i$.

### Why the other waves vanish

A phasor in the signal that starts from $a$ and makes $m$ turns, $x[n] = a\,e^{i2\pi mn/N}$, meets a probe that makes $k$ turns backwards. The angles add, so the product is

$$a\,e^{i 2\pi (m-k) n / N},$$

a phasor that makes $m - k$ turns. This is the difference wave of the integral, now without the sum wave next to it. There are two cases:

- **$k = m$.** The probe undoes the turning, and every product is the same point, $a$. So is the average. This is the reason for the minus sign: the probe turns backwards to bring the matching phasor to rest.
- **$k \ne m$.** The $N$ products are spread evenly around a circle, and they balance: the average is 0. To see it without computing, turn the whole picture by one step. Every point lands on the next one, so the set of points is the same and so is its center. The only point that stays in place when you turn it about the origin is the origin.

The second case has one exception. If $m - k$ is a multiple of $N$, each step is a full turn and nothing moves. That is aliasing, and it is why $k$ stops at $N - 1$: from there on the DFT repeats itself.

Two different probes, multiplied and summed, give zero. Lists of numbers with that property are called **orthogonal**, the word for perpendicular vectors, whose dot product is also zero. It is the reason that one frequency can be measured without the others getting in the way.

### Reading the result

A cosine of amplitude $A$ and phase $\varphi$ that makes $m$ turns is $A\cos(2\pi mn/N + \varphi)$, two phasors of length $A/2$. They turn in opposite directions, and one starts at the angle $\varphi$ and the other at $-\varphi$. Each one answers at its own $k$, so

$$X[m] = \frac{AN}{2}e^{i\varphi}, \qquad X[N-m] = \frac{AN}{2}e^{-i\varphi},$$

and every other output is zero. (This holds for $0 < m < N/2$. At $m = 0$ there is a single, motionless phasor, and $X[0]/N$ is the average level of the signal.)

So the length of $X[m]$ gives the amplitude, and its angle is the phase. In the example, $X[1] = 4 - 4i$ has length $4\sqrt2 = AN/2$, so $A = 2\sqrt2$, and its angle is $\varphi = -45°$. A negative phase is a wave that arrives late, here by an eighth of a turn, as we found by hand.

The next figure shows it on 64 samples of a 3 Hz wave with amplitude 1 and a random phase, wound by probes of 1, 3 and 5 Hz. Look for the panel where the red cross is not at the origin.

![Three panels with the points of a 3 Hz wave times probes of 1, 3 and 5 Hz. At 1 and 5 Hz the points draw loops around the origin and their center of mass is on it. At 3 Hz they draw one circle whose center is at distance 0.5 from the origin.](../../figures/04-dft-fft-and-phasors/phasor-sum.png)

At 3 Hz the points form one circle away from the origin. The probe has stopped one of the two phasors of the wave, at distance $A/2 = 0.5$, and the other one goes around it, now at −6 Hz. Another phase would move the circle around the origin, at the same distance. At 1 and 5 Hz nothing stands still, and the center of mass stays at the origin.

Each output number $k$ is called a **bin**. With a sample rate $f_s$, the recording lasts $N/f_s$ seconds, and $k$ turns in that time is a frequency of

$$f = \frac{k f_s}{N}.$$

Two things follow, and both matter for a guitar:

- **The bins are $f_s/N$ apart, one over the length of the recording in seconds.** The open low E is 82.4 Hz and the F next to it 87.3 Hz. To put them even one bin apart you need about 0.2 s of sound. More samples per second don't help. Only a longer recording does.
- **The upper half repeats the lower half.** Bins above $N/2$ hold the phasors that turn backwards, with frequency $(k - N)f_s/N$. For real samples, $X[N-k]$ is the mirror image of $X[k]$: same real part, opposite imaginary part. It adds nothing, so it is usually dropped.

### Going back

The example ended by rebuilding the samples from the averages. In general, each $X[k]/N$ is the starting point of one phasor. Let them all turn forwards and add them:

$$x[n] = \frac1N\sum_{k=0}^{N-1} X[k]\, e^{+i2\pi kn/N}.$$

This is the **inverse DFT**. So the DFT loses nothing: it is the same signal, written as a list of phasors instead of a list of samples. You can edit the list and go back to sound, and chapter 10 will use that to separate a pick attack from the ringing strings. The [derivations](derivations.md#the-inverse-dft) page has the proof.

### The FFT: the same numbers with less work

Each of the $N$ outputs multiplies all $N$ samples, so a DFT costs $N^2$ multiplications. For one second of sound at 44 100 Hz that is about two billion.

Most of that work is repeated. Take the four samples and separate the ones at even positions, $3, -1$, from the ones at odd positions, $3, -1$. A DFT of two samples is just their sum and their difference, so both halves give $2, 4$. The four outputs we want are combinations of these:

$$X[0] = 2 + 2, \quad X[1] = 4 - i\cdot4, \quad X[2] = 2 - 2, \quad X[3] = 4 + i\cdot 4.$$

For the general case, let $E[k]$ be the DFT of the $N/2$ even samples, and $O[k]$ the DFT of the odd ones. Two observations turn them into $X$.

**The odd samples are one step late.** In the full recording the probe has already turned by $2\pi k/N$ when it meets the first odd sample. The DFT of the odd half doesn't know that and starts from zero, so we add the missing turn:

$$X[k] = E[k] + e^{-i2\pi k/N}\,O[k], \qquad 0 \le k < N/2.$$

That correcting phasor is called the **twiddle factor**.

**The upper half of the outputs is almost free.** The probe $k + N/2$ makes an extra half turn per sample. Between two even samples that is a full turn, which is invisible, so $E$ stays the same. The odd samples start one step later, so all of them get one extra half turn, which is a minus sign:

$$X[k + N/2] = E[k] - e^{-i2\pi k/N}\,O[k].$$

One product serves two outputs, so joining the halves takes only $N/2$ multiplications. And the halves are DFTs too, so the same split works on them, and on their halves, until there is one sample left. The DFT of one sample is the sample itself. If $N$ is a power of two there are $\log_2 N$ rounds of halving, and each round costs $N/2$ in total, because there are twice as many pieces of half the size. The full cost is

$$\frac N2\log_2 N.$$

| $N$ | direct, $N^2$ | by halves, $\frac N2\log_2 N$ | ratio |
|---|---|---|---|
| 8 | 64 | 12 | 5× |
| 1024 | 1 048 576 | 5 120 | 205× |
| 65 536 | 4 294 967 296 | 524 288 | 8192× |

Any method that gets the DFT this way, with a cost that grows like $N\log N$ and not $N^2$, is a **fast Fourier transform** (FFT). It is written $O(N\log N)$ against $O(N^2)$: the $O$ keeps how the cost grows and forgets constant factors such as ½. This version, which splits in two, is the **radix-2** FFT. An FFT is not another transform or an approximation. It returns the same numbers.

<details markdown="1">
<summary>Deep dive: the split, starting from the sum (you can skip this)</summary>

Write the even positions as $n = 2r$ and the odd ones as $n = 2r + 1$, with $r$ from 0 to $N/2 - 1$:

$$X[k] = \sum_r x[2r]\, e^{-i2\pi k(2r)/N} + \sum_r x[2r+1]\, e^{-i2\pi k(2r+1)/N}.$$

The first exponent is $-i2\pi kr/(N/2)$, the probe of a DFT of length $N/2$, so the first sum is $E[k]$. The second exponent is the same plus $-i2\pi k/N$, which doesn't depend on $r$. It comes out of the sum as the twiddle factor and leaves $O[k]$ behind.

The [derivations](derivations.md#the-radix-2-split) page continues with the upper half and with the formula for the cost.

</details>

## The code

The functions are in [`examples/dft_fft.py`](examples/dft_fft.py). One bin is the definition, line by line. Python writes $i$ as `1j`, and an operation between arrays works element by element:

```python
def dft_bin(x, k):
    n = np.arange(len(x))  # 0, 1, ..., N-1
    phasor = np.exp(-2j * np.pi * k * n / len(x))  # the probe, turning backwards
    return np.sum(x * phasor)
```

To get all the bins at once, put one probe in each row of a table. Row $k$ and column $n$ need the angle for $k \cdot n$, and `np.outer(idx, idx)` is the multiplication table of the indices:

```python
def dft_matrix(n):
    idx = np.arange(n)
    return np.exp(-2j * np.pi * np.outer(idx, idx) / n)


def naive_dft(x):
    return dft_matrix(len(x)) @ x
```

The operator `@` takes the dot product of each row with `x`, so each row gives one $X[k]$. A table used like this is called a *matrix*. In that language, the DFT is one matrix times the signal.

The FFT is the split of the previous section. `x[0::2]` means "from position 0, every second element", and `x[1::2]` does the same from position 1:

```python
def fft_radix2(x):
    n = len(x)
    if n == 1:
        return x.copy()
    even = fft_radix2(x[0::2])  # E, a DFT of length N/2
    odd = fft_radix2(x[1::2])  # O, another one
    twiddle = np.exp(-2j * np.pi * np.arange(n // 2) / n) * odd
    return np.concatenate([even + twiddle, even - twiddle])
```

The line with `twiddle` holds the $N/2$ multiplications, and the last one joins the lower and the upper half of the outputs. The file adds type annotations and a check that the length is a power of two.

In real work you call `np.fft.fft(x)`, which returns the same numbers, or `np.fft.rfft(x)`, which returns only bins 0 to $N/2$ and is the usual choice for sound. `np.abs` gives the length of each bin and `np.angle` its angle.

## Try it

### Wind a signal yourself

The notebook has one second of a signal made of two waves: 3 Hz with amplitude 1, and 7 Hz with amplitude 0.5. A slider sets the probe, from 0 to 31 Hz. The red point is the center of mass, $X[k]/N$.

Before you open it, write down the length you expect at 0, 3, 5 and 7 Hz. Then run it and move the slider:

```bash
uv run marimo edit docs/learn/04-dft-fft-and-phasors/notebooks/phasor_sum.py
```

<details markdown="1">
<summary>What you should see</summary>

The red point leaves the origin only at 3 Hz, with length 0.5, and at 7 Hz, with length 0.25: half of each amplitude. At 0, 5 and every other position it stays at 0, even when the curve is large and complicated.

</details>

### The helix in the debugger

The winding pictures don't show time. Pull the points apart along a time axis and they become a helix. The debugger draws one for a synthetic guitar chord, with a slider for the probe and a red line for the center of mass.

First, the simple case: an A string's 110 Hz as a single wave of amplitude 1. (The title of the figure calls it a *partial*, the name for each of the pure waves inside a note. A real string has many; [chapter 07](../07-string-physics-and-karplus-strong/README.md) says why.) Compare where the red line is in the two panels.

![Two helices along a time axis. With a 160 Hz probe the curve coils around the axis and the red center of mass lies on it. With a 110 Hz probe the coil is displaced to one side, and the red line runs parallel to the axis at distance 0.5.](../../figures/04-dft-fft-and-phasors/phasor-helix.png)

At 160 Hz the helix coils around the time axis and the red line lies on the axis. At 110 Hz one of the phasors of the wave has stopped, so the whole coil moves to one side, and the red line with it.

Now a C major chord. Its five strings sound at 130.8, 164.8, 196.0, 261.6 and 329.6 Hz. Predict what the readout does as you go from 160 to 165 and then to 170 Hz. Then start the debugger, open <http://127.0.0.1:8050> and move the "Phasor helix" slider:

```bash
uv run python -m debugger
```

<details markdown="1">
<summary>What you should see</summary>

The readout is about 0.0017 at 160 Hz, 0.0154 at 165 Hz and 0.0013 at 170 Hz. It rises about ten times at the E of the chord and falls again. The clip lasts 2 seconds, so its bins are 0.5 Hz apart, and 5 Hz away is already far. The same happens at the other four strings.

The value is not exactly 0 between the notes. Real notes don't make a whole number of turns in the clip, and they fade. Exercise 7 looks at the first reason.

</details>

## Exercises

**1.** Compute the DFT of $x = 1, 3, 1, -1$ by hand, for $k = 0, 1, 2, 3$. Which waves is it made of? What are the amplitude and the phase $\varphi$ of the one that makes a single turn?

<details markdown="1">
<summary>Solution to exercise 1</summary>

For $k = 1$ the phasor is $1, -i, -1, i$, so $X[1] = 1 - 3i - 1 - i = -4i$. The others are $X[0] = 4$, $X[2] = 1 - 3 + 1 + 1 = 0$, and $X[3] = 4i$, the mirror image of $X[1]$.

$X[0]/4 = 1$ is the level. $X[1]/4 = -i$ has no real part, so there is no cosine, and the sine average is $+1$ (the sign changes), so the sine has amplitude 2. Read as one wave, the length of $X[1]/4$ is 1, so the amplitude is 2, and the angle is −90°: a cosine a quarter turn late, which is that sine. The signal is $1 + 2\sin(2\pi n/4)$. Check it by putting in $n = 0, 1, 2, 3$.

</details>

**2.** The text says that with two probes the phase no longer matters. Show it with integrals. For the signal $\cos(2\pi\,3t - \varphi)$ over one second, where $\varphi$ is how late the wave is, compute the average $c$ with the probe $\cos(2\pi\,3t)$ and the average $s$ with the probe $\sin(2\pi\,3t)$. How far from the origin is the point $(c, s)$? You can use $\cos a\,\sin b = \tfrac12\sin(a+b) - \tfrac12\sin(a-b)$.

<details markdown="1">
<summary>Solution to exercise 2</summary>

Each product gives a wave at the sum, 6 Hz, which averages to 0, and a constant from the difference:

$$c = \tfrac12\cos(-\varphi) = \tfrac12\cos\varphi, \qquad s = -\tfrac12\sin(-\varphi) = \tfrac12\sin\varphi.$$

The distance is $\sqrt{c^2+s^2} = \tfrac12$ for every $\varphi$, and the point is at the angle $\varphi$. With $\varphi = 0$ you get the left column of the first figure. With $\varphi = \pi/2$ the cosine probe gives 0, and the sine probe finds the wave.

</details>

**3.** You record 400 samples at 8000 Hz. (a) How far apart are the bins, in Hz? (b) The recording is a 440 Hz cosine of amplitude 0.5. Which bins are not zero, and what is the length of $X$ there? (c) Which frequency does bin 390 stand for? (d) You want the low E (82.4 Hz) and the F (87.3 Hz) at least one bin apart. How long must the recording be?

<details markdown="1">
<summary>Solution to exercise 3</summary>

(a) $8000/400 = 20$ Hz.

(b) $440/20 = 22$, so bin 22, and its mirror image, bin $400 - 22 = 378$. The length is $AN/2 = 0.5\cdot400/2 = 100$.

(c) It is above $N/2 = 200$, so it is a backwards phasor: $(390 - 400)\cdot20 = -200$ Hz.

(d) The bins are one over the duration apart, so $1/4.9 \approx 0.204$ s, whatever the sample rate. This recording lasts 0.05 s, four times too short.

</details>

**4.** Repeat exercise 1 with the radix-2 split. Write down $E$ and $O$, then combine them. How many multiplications does the formula $\frac N2\log_2N$ count, and how many does the direct sum need?

<details markdown="1">
<summary>Solution to exercise 4</summary>

The even samples are $1, 1$, so $E = 2, 0$. The odd ones are $3, -1$, so $O = 2, 4$. The twiddle factors are $1$ for $k = 0$ and $e^{-i2\pi/4} = -i$ for $k = 1$:

$$X[0] = 2 + 2 = 4,\quad X[1] = 0 - 4i,\quad X[2] = 2 - 2 = 0,\quad X[3] = 0 + 4i.$$

These are the values of exercise 1. The formula gives $\frac42\cdot2 = 4$ multiplications, against 16.

</details>

**5.** (Python.) This code adds three cosines with frequencies and amplitudes that you don't know. Find them with a DFT that you write yourself, without `np.fft` and without printing `freqs` or `amps`.

```python
import numpy as np

rng = np.random.default_rng(59)
sr, n = 1000, np.arange(500)
freqs = 2 * rng.integers(5, 200, size=3)
amps = rng.uniform(0.2, 1.0, size=3)
x = sum(a * np.cos(2 * np.pi * f * n / sr) for f, a in zip(freqs, amps))
```

<details markdown="1">
<summary>Solution to exercise 5</summary>

The bins are $1000/500 = 2$ Hz apart, and bins 0 to 250 are enough because $x$ is real. The amplitude is twice the length of the average:

```python
for k in range(251):
    X = np.sum(x * np.exp(-2j * np.pi * k * n / 500))
    if abs(X) > 1:
        print(2 * k, "Hz, amplitude", round(2 * abs(X) / 500, 2))
```

It prints 238 Hz with amplitude 0.5, 300 Hz with 0.35 and 316 Hz with 0.29. Print `freqs` and `amps` to check. The test `abs(X) > 1` is there because rounding leaves tiny values, not exact zeros, in the empty bins.

</details>

**6.** Take the samples of the example, $3, 3, -1, -1$, and delay them by one position, moving the last one to the front: $-1, 3, 3, -1$. Compute $X[1]$ and compare it with the old $4 - 4i$. What changed and what did not? Say what a delay does to $X[k]$ in general, and what that means for a program that looks for notes.

<details markdown="1">
<summary>Solution to exercise 6</summary>

$X[1] = -1 - 3i - 3 - i = -4 - 4i$. The length is still $4\sqrt2$. The angle went from −45° to −135°, a quarter turn backwards, and indeed $(4 - 4i)(-i) = -4 - 4i$.

In general, each sample now meets the probe one step later, when the probe has turned by another $2\pi k/N$. That extra turn is the same for all the samples, so it multiplies the whole sum: the new $X[k]$ is $e^{-i2\pi k/N}$ times the old one. This is the reasoning that gave the twiddle factor.

A delay changes angles and never lengths. The lengths say which notes sound, and the angles hold when. A program that looks for notes can use the lengths and not care about the exact instant at which the recording started.

</details>

**7.** (Python.) Take 64 samples at 64 Hz of a cosine of 3 Hz, and then of 3.5 Hz. Print $|X[k]|/N$ for $k = 0$ to $32$ in both cases. Why does the second one have no zeros? Think about where the points of $k = 3$ end up.

<details markdown="1">
<summary>Solution to exercise 7</summary>

```python
n = np.arange(64)
for f in (3, 3.5):
    x = np.cos(2 * np.pi * f * n / 64)
    print(f, np.round(np.abs(np.fft.rfft(x)) / 64, 3))
```

At 3 Hz only bin 3 is not zero, with 0.5. At 3.5 Hz the largest values are 0.295 in bin 3 and 0.339 in bin 4, and every other bin has something, down to 0.016.

The argument for the zeros needs the products to go around the circle a whole number of times. Against the probe $k = 3$, a phasor of 3.5 Hz makes half a turn in the whole recording. Its points cover half of the circle, nothing balances them on the other side, and the center of mass is far from the origin. For any other $k$ there is also a half turn left over. It matters less the more full turns there are, so the values get smaller away from 3.5 Hz without reaching 0.

</details>

## In this project

**The core calls `numpy.fft`.** An FFT of our own would be slower and would teach nothing beyond this chapter, so `numpy.fft` is one of the allowed primitives. The functions in `examples/` are learning code and stay outside `chordp`. [Their tests](examples/test_dft_fft.py) compare them with `numpy.fft.fft` on random signals, within $10^{-9}$, and [another file](examples/test_chapter_numbers.py) checks the numbers of this chapter.

**There is no A/B test against librosa here.** The spectral functions of librosa call an FFT library too, so `numpy.fft` is the oracle for this chapter. The comparison with librosa is in [chapter 06](../06-time-frequency-uncertainty/README.md), for the STFT.

Choices, with their alternatives:

- **Recursive radix-2, not iterative.** The recursion follows the derivation line by line. The iterative form first reorders the samples and then combines them in place. It avoids creating new arrays at each level, but it hides the idea.
- **Only powers of two, with an error otherwise.** `fft_radix2` raises `ValueError` for other lengths. Adding zeros in silence would compute the spectrum at other frequencies. `naive_dft` takes any length, and so does `numpy.fft`: it splits by other factors than 2, and uses Bluestein's algorithm for large primes (see the references).
- **numpy's sign and scale.** A minus sign in the exponent and no $1/N$, so that results compare without conversion.

What we measured, with `naive_dft`, `fft_radix2` and `numpy.fft.fft` on random signals (the times depend on the machine):

- **Counting multiplications is not timing.** The recursive version does far fewer of them, but it is Python code that calls itself $2N - 1$ times. It overtakes the matrix only between $N = 64$ and $N = 256$, and `numpy.fft`, which is compiled, was faster than both at every size we tried, from 2 to 4096.
- **The FFT is also more accurate.** Each output goes through $\log_2 N$ additions and not $N$, so there is less rounding error. At $N = 1024$ the typical difference from numpy was about $10^{-14}$ for `fft_radix2` and $4\cdot10^{-12}$ for the matrix.

**The helix panel.** The math is `helix` in [`debugger/analysis.py`](../../../debugger/analysis.py). It draws at most 4000 points (`MAX_HELIX_POINTS`) and at least 16 per turn of the probe (`MIN_POINTS_PER_TURN`), so for a fast probe you see only the beginning of the clip. The center of mass always uses every sample. The [feature flag](../00-how-to-use-this-repo/README.md#the-debugger-and-its-feature-flags) `show-helix=off` hides the panel.

**Figures.** They are built in [`debugger/figures/dft.py`](../../../debugger/figures/dft.py), and these commands write them to `docs/figures/04-dft-fft-and-phasors/`:

```bash
uv run python -m debugger.export wave-product
uv run python -m debugger.export two-phasors
uv run python -m debugger.export dft-by-hand
uv run python -m debugger.export phasor-sum     # --seed 1 for another phase
uv run python -m debugger.export phasor-helix   # --seed 1 for another phase
uv run pytest docs/learn/04-dft-fft-and-phasors
```

The export needs Chrome. If it is missing, run `uv run plotly_get_chrome` once.

## What goes wrong

- **Taking the bin number for the frequency.** You see a peak at 22 and look for a 22 Hz tone. Bin $k$ is $kf_s/N$ Hz. The two agree only when the recording lasts exactly one second.
- **Reading the upper half as high notes.** The plot of `np.fft.fft` has a second set of peaks, a mirror image of the first. Those are the phasors that turn backwards. Use `rfft` for real signals.
- **Forgetting the scale.** The peak of a wave of amplitude 1 is 512 when $N = 1024$, and grows with the recording. Divide by $N$ and double it, except in bins 0 and $N/2$, which have no mirror image to share with.
- **Adding zeros to separate two close notes.** A recording extended with zeros has more bins, and the plot looks finer. But the new values are only points in between on the same curve. What separates two notes is more seconds of sound.
- **Expecting a clean peak from a real note.** A frequency between two bins spreads over all of them, as in exercise 7. It is not a bug, and [chapter 05](../05-windows-and-spectral-leakage/README.md) is about it.

## Summary

- Multiplying by a probe moves the wave of the same frequency to 0 Hz, and averaging removes everything else.
- A cosine and a sine together find the wave whatever its phase. A phasor, $e^{-i2\pi kn/N}$, is both at once.
- $X[k]/N$ is the center of mass of the signal wound by the probe $k$. For a wave of amplitude $A$, its length is $A/2$ and its angle is the phase.
- Bin $k$ is the frequency $kf_s/N$, so finer bins need a longer recording.
- The FFT gives the same numbers by splitting the samples in even and odd, again and again. It needs $\frac N2\log_2N$ multiplications in place of $N^2$.

All the zeros in this chapter needed waves that make a whole number of turns in the recording, and a guitar string almost never does. The [next chapter](../05-windows-and-spectral-leakage/README.md) shows what happens then, and how to limit the damage.

## Where to go next

Start here:

- *Video, 20 min.* 3Blue1Brown, [But what is the Fourier Transform? A visual introduction](https://www.youtube.com/watch?v=spUNpyF58BY), 2018. The winding picture and the center of mass, in motion. It works with continuous time, so it has integrals where we have sums.
- *Video, 29 min.* Reducible, [The Discrete Fourier Transform: Most Important Algorithm Ever?](https://www.youtube.com/watch?v=yYEMxqreA10), 2023. Follows almost the same route as this chapter: samples, a cosine probe, the problem with the phase, and the sine that solves it.
- *Video, 4 min.* 3Blue1Brown, [e^(iπ) in 3.14 minutes, using dynamics](https://www.youtube.com/watch?v=v0YEaeIClKY), 2019. The argument about velocity that we used for Euler's formula.
- *Interactive page.* Jack Schaedler, [Circles Sines and Signals: a walkthrough of the DFT](https://jackschaedler.github.io/circles-sines-signals/dft_walkthrough.html). An animation of every multiplication and sum in a DFT of 8 samples.

Going deeper:

- *Notebook.* Müller, FMP Notebooks, [Discrete Fourier Transform (DFT)](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C2/C2_DFT-FFT.html). The matrix as a picture, the FFT and their running times, in Python. The free companion of section 2.4 of Müller, [*Fundamentals of Music Processing*](https://doi.org/10.1007/978-3-030-69808-9), 2nd edition, 2021 (paywalled).
- *Blog post.* Jake VanderPlas, [Understanding the FFT Algorithm](https://jakevdp.github.io/blog/2013/08/28/understanding-the-fft/), 2013. Starts from our matrix and our recursion, and makes the recursion fast in numpy.
- *Video, 28 min.* Reducible, [The Fast Fourier Transform (FFT): Most Ingenious Algorithm Ever?](https://www.youtube.com/watch?v=h7apO7q16V0), 2020. Arrives at the same split from a different problem, multiplying polynomials.
- *Book, free online.* Smith, *Mathematics of the Discrete Fourier Transform*, 2nd edition, 2007, [The DFT Derived](https://ccrma.stanford.edu/~jos/mdft/DFT_Derived.html). Builds the DFT from orthogonal waves, one small step at a time. It writes $j$ for $i$, and its [Phasor](https://ccrma.stanford.edu/~jos/mdft/Phasor.html) is only the fixed starting point, while in this book a phasor is the turning point.
- *Book, free online.* The same book on lengths that are not powers of two: the [mixed-radix](https://ccrma.stanford.edu/~jos/mdft/Mixed_Radix_Cooley_Tukey_FFT.html) FFT splits by any factor of $N$, and [Bluestein's algorithm](https://ccrma.stanford.edu/~jos/mdft/Bluestein_s_FFT_Algorithm.html) handles every length, primes included.
- *Book.* Oppenheim and Schafer, [*Discrete-Time Signal Processing*](https://ocw.mit.edu/courses/res-6-dtsp-discrete-time-signal-processing/), 3rd edition (free from MIT OpenCourseWare), ch. 8 (the DFT) and ch. 9 (FFT algorithms). The standard textbook, for when you want every property with its proof.

Original source:

- *Paper.* Cooley and Tukey, [An algorithm for the machine calculation of complex Fourier series](https://doi.org/10.1090/S0025-5718-1965-0178586-1), Mathematics of Computation, 1965. The five pages that made the FFT known.
