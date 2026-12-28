# 09. Onset detection

Strum C, G, A minor and D minor, one second each, and tap along. You tap four times without thinking. Now look at the recording: the sound never stops, each chord rings into the moment the next one starts, and each strum is really five or six strings that start 10 to 30 ms apart. Where, in that list of numbers, does a strum begin?

The detector needs the answer before it can name any notes. To find the notes of the G chord it has to look at the stretch of sound where the G rings, and not at a mix of the end of the C and the start of the G. This chapter finds one time per strum, the **onset**, and measures how far that time can be trusted.

## Before you start

You need [chapter 03](../03-sampling-and-aliasing/README.md) for the sample rate $f_s$, [chapter 04](../04-dft-fft-and-phasors/README.md) for the DFT, its bins and their magnitude, [chapter 05](../05-windows-and-spectral-leakage/README.md) for the Hann window, which is near zero at its two ends, and [chapter 06](../06-time-frequency-uncertainty/README.md) for the STFT: frames of `n_fft` samples, a hop between them, and the `n_fft // 2` zeros of `center` padding. From [chapter 07](../07-string-physics-and-karplus-strong/README.md) you need only the picture of a strum: strings started one after another, each ringing with its partials and fading. Decibels are explained here, because chapter 01 is not written yet.

After this chapter you can:

- compute the spectral flux of a small spectrogram by hand, in decibels;
- say why the flux uses the logarithm of the magnitude and a floor, and what a quiet string or a hiss does to it;
- pick onsets from a curve with an adaptive threshold, by hand;
- give the time that a flux value stands for, and explain why the time of the frame's center is wrong by a constant;
- predict when the strings of a strum merge into one onset, and when a strum is missed.

Three sections after "Try it" are marked **Side trip**: how close two sounds can be and still be heard as two, the tempo from the same curve, and what noise does to the flux. The rest of the chapter does not need them.

## The idea

The figure shows four strums, 0.75 s apart: the waveform, the spectrogram of chapter 06, and, at the bottom, the curve this chapter builds. Look at the spectrogram first.

![Top: the waveform of four strums, 0.75 s apart. Middle: their spectrogram up to 3 kHz, where each strum is a vertical edge after which many horizontal lines, the partials, start and slowly fade. Bottom: the onset strength, scaled to between 0 and 1, with one tall spike at each strum and almost nothing between them. A dotted threshold line rises around each spike. Red crosses mark four detected onsets, each a few milliseconds from the green dashed line of a true strum onset. Gray dotted lines mark when each string starts.](../../figures/09-onset-detection/onset-detection.png)

Each strum is a vertical edge: in a few frames many bins light up at once, and then they fade slowly as the strings ring out. An onset is where new energy appears in places that had none.

So compare each frame with the frame before it, bin by bin, and keep only the bins that got louder. A string that fades makes its bins quieter, and getting quieter is never the start of anything, so those bins count as zero. Then average over all the bins. That gives one number per frame, large when much of the spectrum got louder at once. This number is the **onset strength**, and this way of computing it is the **spectral flux**. It is the bottom curve: one spike per strum, even though each strum has five or six gray lines, one per string. The first spike is the tallest, because that strum starts from silence. The others start while the previous chord is still ringing.

The second step reads that curve. A strum makes a tall, narrow peak, while a ringing chord gives a low, noisy floor. **Onset picking** keeps the peaks that stand out from their neighbourhood: a peak must beat the values just before it and rise a fixed margin above the local average. The local average plus that margin is the **adaptive threshold**, the dotted line. It is lower in a quiet passage than in a busy one. The red crosses are the onsets it picked.

Two decisions shape everything else, and most of this chapter is about them. The first is to measure "got louder" as a ratio, in decibels, and not as a difference of amplitudes. The second is which moment a frame stands for, since a frame lasts 93 ms (2048 samples at 22 050 Hz, the settings of this chapter) and an onset is an instant.

## An example by hand

### Decibels in three lines

A ratio of amplitudes $a/a_0$ is $20\log_{10}(a/a_0)$ **decibels** (dB). Each factor of 10 in amplitude adds 20 dB, so 1, 0.1 and 0.001 are 0, −20 and −60 dB below an amplitude of 1. Halving is $20\log_{10}0.5 = -6.02$ dB. The 20 and not 10 is there because a sound's power goes as its amplitude squared, and the decibel was first defined for power: $10\log_{10}(a^2) = 20\log_{10}a$.

A magnitude of exactly 0 would be $-\infty$ dB. So we set a **floor**: anything more than 80 dB below the loudest value in the clip is raised to that level. Silence sits on the floor.

### The flux of three bins

Here is a spectrogram of three bins and four frames. Bin A is a string that starts in frame 1 and loses half its amplitude by frame 2. Bin B is a second string, ten times weaker, that starts in frame 3. Bin C is a faint hiss that is there from the start.

| Magnitude | frame 0 | frame 1 | frame 2 | frame 3 |
|---|---|---|---|---|
| bin A | 0 | 1 | 0.5 | 0.5 |
| bin B | 0 | 0 | 0 | 0.1 |
| bin C | 0.001 | 0.001 | 0.001 | 0.001 |

The loudest value is 1, so the floor is −80 dB. In decibels:

| dB | before | frame 0 | frame 1 | frame 2 | frame 3 |
|---|---|---|---|---|---|
| bin A | −80 | −80 | 0 | −6.02 | −6.02 |
| bin B | −80 | −80 | −80 | −80 | −20 |
| bin C | −80 | −60 | −60 | −60 | −60 |

The column "before" is the silence before the clip: frame 0 has to be compared with something, and before the recording there was nothing. Now take each frame minus the one before it, replace the negative values by 0, and average the three bins:

| | frame 0 | frame 1 | frame 2 | frame 3 |
|---|---|---|---|---|
| rises A, B, C | 0, 0, 20 | 80, 0, 0 | 0, 0, 0 | 0, 60, 0 |
| flux (dB) | **6.67** | **26.67** | **0** | **20** |

Read it back. Frame 1 is the big one: string A went from nothing to full, 80 dB in one bin. In frame 2 string A faded by 6 dB, and the flux ignores it. In frame 3, string B arrives with a tenth of A's amplitude and still adds 60 dB, three quarters of A's 80: the logarithm measures how many times louder a bin became, and a string that rises out of silence becomes many times louder even when it is soft. In frame 0 the hiss starting with the clip scores 6.67: to this measure, a noise that starts is an onset too.

With plain amplitudes the rises would be 1 for A and 0.1 for B, so the second string would count ten times less. That is the case for the logarithm.

### Picking by hand

Take a curve of nine frames at 10 frames per second:

$$0,\ 1,\ 0,\ 0,\ 3,\ 0,\ 0,\ 0.5,\ 0.$$

First scale it to between 0 and 1, here by dividing by its largest value, 3. The peaks become $1/3$ at frame 1, $1$ at frame 4 and $1/6$ at frame 7. Then a frame is an onset if:

1. it is the largest value from one frame before it to one frame after it;
2. it is at least $\delta = 0.1$ above the mean of the frames from two before it to two after it (the window stops at the ends of the curve);
3. it comes after the frame that follows the previous onset (a wait of one frame).

Frame 1: the mean of frames 0 to 3 is $1/12$, so the threshold is $0.183$, and $1/3$ passes. Frame 4: the mean of frames 2 to 6 is $0.2$, the threshold $0.3$, and 1 passes. Frame 7: the mean of frames 5 to 8 is $1/24$, the threshold $0.142$, and $1/6 = 0.167$ passes. Three onsets. Raise $\delta$ to 0.15 and frame 7 needs $0.192$: it is dropped, and the other two stay.

### What time is frame 42?

Frames of 2048 samples with a hop of 512, at 22 050 Hz, with `center` padding. A strum starts at exactly 1 s, sample 22 050. With the padding, frame $m$ covers samples $512m - 1024$ to $512m + 1024$, so the first frame that holds sample 22 050 is frame 42: it covers 20 480 to 22 528. That is the frame whose flux rises.

Which time should frame 42 report? Its center, $42\cdot512/22\,050 = 0.975$ s, is 24.8 ms early. Frame 42 differs from frame 41 by the 512 samples at its right end, 22 016 to 22 528, and a sound that starts first shows in the frame whose new samples hold its start. Their first sample is at $22\,016/22\,050 = 0.998$ s, 1.5 ms early. Their last, which librosa reports, is at 1.022 s, 21.7 ms late.

## The math

### The log spectrogram

Call $X[k, m]$ the STFT, bin $k$ of frame $m$, as in chapter 06. In decibels, with a floor:

$$L[k, m] = \max\!\Big(20\log_{10}\max\big(|X[k,m]|,\ a_{\min}\big),\ L_{\text{peak}} - R\Big).$$

$a_{\min} = 10^{-5}$ only keeps $\log_{10}$ away from 0. $L_{\text{peak}}$ is the largest value of the clip, in dB, and $R = 80$ dB is the range kept below it. In a clip whose loudest bin is 500 (54 dB), take a bin that holds almost nothing, $10^{-4}$ in one frame and $10^{-2}$ in the next. Without the floor it would "rise" by 40 dB. A spectrogram has hundreds of such bins between the partials, and their jitter would bury the strums. With the floor at $54 - 80 = -26$ dB, both values sit on it and the bin adds nothing.

### The flux

With $K$ bins, frame $m$ is compared with frame $m - \ell$, where the **lag** $\ell$ is usually 1:

$$\text{flux}[m] = \frac1K \sum_{k=0}^{K-1} \max\big(0,\ L[k,m] - L[k,m-\ell]\big).$$

The frames before the clip, $m - \ell < 0$, are silence: they sit on the floor. The $\max(0, \cdot)$ is called **half-wave rectification**, after the circuit that lets a current through in one direction only. Exercise 2 shows why the flux needs it.

A string that enters a bin where only the floor $F$ was gives a rise of $L - F$, where $L$ is the string's level in that bin. Twice the amplitude is 6 dB more rise, not twice the rise. So a soft strum after silence counts almost as much as a loud one. That stops being true when the bin is not empty, which is the next section.

### The adaptive threshold and the picker

The picker first scales the curve to $[0, 1]$:

$$\tilde f[m] = \frac{\text{flux}[m] - \min \text{flux}}{\max\text{flux} - \min\text{flux}}.$$

Frame $m$ is an onset when all three conditions hold:

1. $\tilde f[m] = \max\big(\tilde f[m - a], \dots, \tilde f[m + b]\big)$, a local peak;
2. $\tilde f[m] \ge \operatorname{mean}\big(\tilde f[m - c], \dots, \tilde f[m + d]\big) + \delta$, above the adaptive threshold;
3. more than $w$ frames after the previous onset.

The windows are set in seconds and turned into frames at $f_s/H$ frames per second, rounded to the nearest frame. The defaults are $a$ = 30 ms, $b$ = 0, $c = d$ = 100 ms, $\delta = 0.07$ and a wait $w$ of 30 ms. At 22 050 Hz with a hop of 512 there are 43.07 frames per second, so $a, b, c, d, w$ are 1, 0, 4, 4 and 1 frames.

With $b = 0$ a frame only has to beat the frames before it, not the ones after. On a rise that lasts several frames, the first frame that also clears the threshold is taken, and the wait then skips the next $w$ frames. A rise that lasts longer than that can be picked again, which is what happens with long lags. So the picker reports where a rise starts, not where it peaks. It works through the frames in order, and this is why it keeps the earliest frame of a cluster.

A wait of one frame means two onsets are at least two hops apart: 46 ms here. Exercise 5 shows that this, and not the frame, is what merges the strings of a fast strum.

### What "when" means for a frame

Chapter 06 gave frame $m$ the time of its center, $mH/f_s$, and for a picture of the sound that is the natural choice. The flux is not a picture of one frame: it compares two frames that share all but $H$ samples. As with frame 42, frame $m$ (with $N$ = `n_fft`) holds one block of $H$ samples that frame $m - 1$ does not:

$$\big[(m-1)H + N/2,\ \ mH + N/2\big).$$

A sound that starts first shows in the frame whose new block holds its start, and that is the frame the picker usually takes. So the flux value of frame $m$ gets the time of the first new sample,

$$t_m = \frac{(m-1)H + N/2}{f_s},$$

and the frames compared with the silence before the clip get $t = 0$: anything in them is new, the first sample of the clip included. A frame lasts 93 ms at the defaults, but the start of a sound is located to the 23 ms of its new block.

The figure puts the same flux values at three times: the frame center, ours, and librosa's, which is the last new sample, $H$ later than ours. The red cross is the frame the picker takes.

![Three panels with the same flux curve of a tone that starts from silence, drawn at three times per value, with the picked frame marked by a red cross. A green dashed line marks the start of the tone. The picked frame is the first one that rises, before the peak. With the frame center it is 39 ms before the start. With our time it is 15 ms before it. With librosa's time it is 8 ms after it.](../../figures/09-onset-detection/flux-frame-time.png)

The picked frame is not the peak: it is the first frame of the rise, which already beats the frame before it and clears the threshold. Its new block holds the start of the tone, so our time is up to one hop early, here 15 ms. The center time is $N/2 - H$, 23.2 ms, before ours, for every onset.

That constant matters because of how onsets are scored. The [evaluation bench](../00-how-to-use-this-repo/bench.md) counts a detected onset as right when it is within ±50 ms of a true one, the **tolerance**. It reports **recall**, the share of true strums that were found, and **precision**, the share of reported onsets that are true. With our time the mean error on the bench is −4.9 ms. With the center it would be −28.1 ms, more than half of the tolerance, lost to a convention. No setting of the threshold can repair that, because every onset moves by the same amount.

Our time is not exact either. Over 300 tones from silence at random times and pitches, the error stays between −0.84 and +0.41 hops at every `n_fft` from 512 to 4096, with the hop at a quarter of it. The mean depends on the sound (200 of each, at the defaults):

| Sound from silence | Picked frame is the first that holds it | Mean error |
|---|---|---|
| a single-sample click | 98 % | −0.47 hops |
| a decaying tone | 76 % | −0.24 hops |
| a strum | 66 % | −0.15 hops |

When the first frame is taken, the error is minus the position of the start in its block, and when the next frame is taken it is one hop minus that position. The Hann window is near zero at its edges, so a sound that starts late in a block puts little energy into that first frame. Its rise is then below the threshold, whose local mean includes the bigger frames after it, and the picker takes the next frame. So the starts whose first frame is taken are the earlier ones in their block, and the late ones move on: in these 200 clips the taken starts sit on average at 0.48 of a hop for clicks, 0.35 for tones and 0.32 for strums, and the ones that move on at 0.82 to 0.99. A click has all its energy in one sample, so almost every start is taken where it is, uniformly spread, and the mean error is about minus half a hop. For tones and strums the taken starts are earlier, which makes their error smaller, and the moved ones add a positive error. Both pull the mean toward zero. Which point of the block to report is a choice made by measuring. For strums ours is the best of the three, and also better than the middle of the block, which would be +0.35 hops.

With a lag $\ell > 1$ the rise lasts $\ell$ frames, but the picker takes the first of them, so the time stays the same. This is why the rule is "new since frame $m - 1$" and not "new since frame $m - \ell$".

### Why a loud strum hides a soft one

Make every other strum softer and the flux peaks change like this. Each column is 24 soft strums, 1 s apart, in six clips whose first strum starts from silence:

| Soft strums | 0 dB | −10 dB | −20 dB | −30 dB | −40 dB |
|---|---|---|---|---|---|
| flux peak of a soft strum (dB), median (the middle value once sorted) | 17.5 | 11.4 | 6.9 | 2.8 | 1.1 |
| range over the 24 | 13.2 to 24.0 | 9.5 to 15.2 | 4.8 to 9.1 | 2.0 to 3.9 | 0.8 to 1.4 |
| flux peak of the first strum (dB), median | 30.8 | 31.5 | 31.5 | 31.5 | 31.5 |

The first 10 dB of level cost about 6 dB of flux. After that, each 10 dB softer cuts the median peak by 40 to 60 %: from 11.4 to 6.9, 2.8 and 1.1 dB. A soft strum does not start from silence. The frame whose new block holds its start is 93 ms long, so it also holds the 70 ms or so of the loud chord just before it. In the bins where the loud chord's partials and their leakage are, the level barely changes. Only the bins where the soft chord ends up louder than what the loud one left there rise, and they rise by the difference. The softer the strum, the fewer such bins.

The picker then makes it worse, because it scales the curve by its largest value, the first strum rising from silence. Take one soft strum at −30 dB, the one at 1 s of `strums([0, 1, 2, 3], seed=1, gains_db=[0, -30, 0, -30])` in [`experiments.py`](examples/experiments.py). Its peak is 2.9 dB, and the first strum's is 30.7 dB, so it scales to $2.9/30.7 = 0.094$. The threshold around it is the local mean, 0.038, plus $\delta = 0.07$: 0.108. It is missed. This is the price of one scale for the whole clip: the loudest event sets the bar for all the others.

### Why close strings merge

A strum is five or six onsets, one per string. The goal is one onset per strum, and the frame length is what makes that possible, at a price.

First a single string. In the next figure an open B string starts at 0.5 s while a low E rings, seen through three frame lengths with the same hop of 256. The flux is in dB, not scaled.

![The flux of one string entering at 0.5 s, for three frame lengths. With n_fft 512 it is one sharp spike of 40.1 dB in one frame. With 2048 the rise is spread over about four frames and peaks at 12.5 dB. With 4096 it is spread over about seven frames and peaks at 7.9 dB.](../../figures/09-onset-detection/string-rise.png)

The short window takes in the new string in one hop: one spike of 40.1 dB. The longer ones take it in gradually. A Hann window grows slowly from its edge, so as the start of the string moves from the edge toward the middle of a long window, each hop adds only a little more of it, and the rise is spread over more frames: counting the frames above a quarter of the peak, one at 512, three at 2048 (peak 12.5 dB) and five at 4096 (peak 7.9 dB). The longer the window, the lower and wider the rise of one string.

Now six strings, 60 ms apart. The hop is again 256 in every row, so only the frame length changes, and the 60 ms gap is longer than the picker's minimum distance between onsets. Watch the peaks after the first.

![Four panels, one per frame length, with the scaled flux of one strum of six strings 60 ms apart, its threshold and its detected onsets. At n_fft 512 and 1024 there are six clear peaks and six onsets. At 2048 the five later peaks are low and two of them fall under the threshold: four onsets. At 4096 the later strings make one low flat plateau and there is one onset.](../../figures/09-onset-detection/strum-merging.png)

The peaks of the later strings shrink before they join, as the single string predicts. In the scaled curve their mean height is 0.28 at `n_fft` 1024, 0.14 at 2048 and 0.04 at 4096 (at 512, where the hop is half the frame, it is 0.24). Once one string's rise lasts longer than the gap to the next string, the next one starts rising before the dip after the last one, and the dip fills in. At 2048 the dips are still there, but the peaks are so low that the threshold drops two of them. At 4096 they have joined into one flat plateau, 0.04 high.

Two limits merge strings. With the default picking windows, two onsets are at least about 46 ms apart at hops of 256 and 512, whatever the frame length (exercise 5). Above that the frame decides: at 2048, strings up to about 50 ms apart stay one onset, and from 60 ms they split. The bench strums have their strings 10 to 30 ms apart, so at the default `n_fft` each is one onset. A slow arpeggio is not. "In this project" has the full table of counts.

## The code

The stages are in [`src/chordp/dsp/onsets.py`](https://github.com/urielsv/ChordP/blob/main/src/chordp/dsp/onsets.py). The log spectrogram and the flux follow the two formulas. `np.maximum` works element by element, so one line floors a whole array:

```python
def log_magnitude(magnitude, range_db):
    db = 20.0 * np.log10(np.maximum(magnitude, AMIN))
    floor = max(SILENCE_DB, db.max() - range_db)  # L_peak - R
    return np.maximum(db, floor), floor


def spectral_flux(magnitude, config):
    db, floor = log_magnitude(magnitude, config.range_db)
    before = np.full((db.shape[0], config.lag), floor)  # the silence before the clip
    previous = np.concatenate([before, db], axis=1)[:, : db.shape[1]]  # L[k, m - lag]
    return np.maximum(db - previous, 0.0).mean(axis=0)  # rectify, average over k
```

`SILENCE_DB` is what a magnitude of 0 becomes, $20\log_{10}a_{\min} = -100$ dB, so the floor never goes below it even in a silent clip. `previous` is the spectrogram moved `lag` frames to the right, with silent frames put in front, so `db - previous` is every difference at once. `.mean(axis=0)` averages down each column, over the bins.

The picker is a loop, because the wait makes each decision depend on the previous one. The code calls the onset strength curve `envelope`, as librosa does. `normalize` computes $\tilde f$, `config.windows` turns the windows from seconds into frames ($a, b, c, d, w$ are `pre_max`, `post_max`, `pre_avg`, `post_avg`, `wait`), and `adaptive_threshold` gives the dotted line of the figures:

```python
x = normalize(envelope)
w = config.windows(frame_rate)
threshold = adaptive_threshold(x, w, config.delta)
onsets, n = [], 0
while n < len(x):
    local = x[max(n - w.pre_max, 0) : n + w.post_max + 1]
    if x[n] == local.max() and x[n] >= threshold[n]:
        onsets.append(n)
        n += w.wait + 1  # skip the next `wait` frames
    else:
        n += 1
```

The time of each value is one line, plus the frames compared with silence:

```python
m = np.arange(n_frames)
times = ((m - 1) * hop - pad + n_fft) / sr  # the first sample new since frame m - 1
times[:lag] = 0.0  # compared with the silence before the clip
```

`detect_onsets` runs the three stages: an STFT, the strength and the picking. It takes each one as an argument, so the debugger can swap ours for librosa's. It gives the picker only the frames whose window ends inside the clip ("In this project" says why), and it keeps one onset when two picks share a time, which can only happen among the frames compared with silence, all at time 0.

## Try it

### In the debugger

Start the debugger and open <http://127.0.0.1:8050>:

```bash
uv run python -m debugger
```

The "onsets" panel shows the waveform over the scaled flux, with the threshold, the detected onsets in red, the true strum onset in green and every string in gray. The line above it gives the times. The clip is one strummed chord.

Write down your predictions first, then check each one:

1. With the default C major, strings 20 ms apart: how many onsets, and at what time?
2. Set the strum delay to 60 ms and the hop to 256. How many onsets at `n_fft` 512, and at 4096?
3. Back at the defaults, drag the "Threshold delta" slider up from 0.07. At what value does the onset disappear, and why so late?

<details markdown="1">
<summary>What you should see</summary>

1. One onset at 0.000 s. All five strings land inside the first frames, and those are compared with the silence before the clip, so their time is 0.
2. Five onsets at 512, one per string, and one onset at 4096. The hop is the same in both, so the frame is what changed.
3. It survives up to $\delta = 0.72$ and is gone at 0.73. The strum starts from silence and is the largest value of the curve, so it scales to 1. The mean of the frames around it, over ±100 ms, is 0.27, because it includes the peak itself and the fall after it. So the threshold passes 1 when $\delta$ passes 0.73. A strum after another strum, which is never the largest value, would have gone long before.

</details>

### With your ears

This writes a few sounds to `data/sounds/09-onset-detection/`, which git ignores:

```bash
uv run python docs/learn/09-onset-detection/examples/experiments.py --sounds
```

`clicks-*.wav` are pairs of clicks 0.5, 2, 5 and 20 ms apart. `strum-*-down.wav` and `strum-*-up.wav` are an E major strum, low string first or high string first, with its strings 5, 15, 30 or 60 ms apart. Before you listen, guess the shortest gap at which you hear two clicks and not one, and the shortest at which you can tell a down strum from an up strum. The first side trip says what experiments found.

## Side trip: two sounds or one?

The ear separates sounds in time far better than our detector does, and it answers two questions with different precision. Hirsh (1959) played pairs of short sounds to listeners. A gap of a few milliseconds was enough for them to report two sounds instead of one. To say which of the two came first, they needed 15 to 20 ms, whatever the sounds were: short or long, high or low, narrow or wide in frequency. Hirsh concluded that judging order uses something beyond the ear itself.

On a guitar the two thresholds land right on the strum, whose strings start 10 to 30 ms apart. Carry Hirsh's numbers over from his clicks and tones to strings, which is an extrapolation: strings 5 ms apart should already be heard as more than one sound, but in no order you can tell, and from about 20 ms on the order, down or up, should be audible. Play `strum-5ms-down.wav` against `strum-5ms-up.wav`, then the 30 ms pair, and see whether your ears agree. The spectral flux merges strings far later than the ear hears two sounds: at the defaults it reports one onset up to about 50 ms. For a chord detector that is the right side to err on.

How solid is this? It is one classic laboratory study with clicks and tones, and its abstract gives the numbers above. The thresholds vary with the listener and with training, and gap detection in noise is a separate question with its own numbers. Take "a few ms" and "15 to 20 ms" as orders of magnitude.

## Side trip: the tempo, from the same curve

A song's **tempo** is how many beats it has per minute (BPM). Strums 0.5 s apart are 120 BPM. The onset strength already holds the answer, without picking a single onset: slide the curve against a copy of itself, and it lines up with itself best when the shift is one beat.

Make the curve zero-mean, $e[m] = \text{flux}[m] - \overline{\text{flux}}$, and for every shift $s$ in frames compute

$$r[s] = \sum_m e[m]\, e[m+s].$$

This is the **autocorrelation**, the dot product of the curve with itself shifted. A spike times a spike is large and positive, so $r[s]$ is large when the spikes of the shifted copy land on the spikes of the original. Take the largest $r[s]$ for shifts between 40 and 240 BPM, and the tempo is $60 f_s/(Hs)$.

`tempo_bpm` in [`experiments.py`](examples/experiments.py) does this with a hop of 256. Twelve strums 0.5, 0.4 and 0.75 s apart give 120.2, 152.0 and 79.5 BPM, for 120, 150 and 80. The error is the frame grid: at 86 frames per second a period of 0.4 s is 34.45 frames, and the nearest whole shift, 34 frames, is 152 BPM.

Now strum eighth notes, two per beat at 120 BPM, with every other strum 12 dB softer, as a player who accents the beat does. The strums are 0.25 s apart, 240 BPM, and that is inside the range. The autocorrelation still says 120.2: the loud strums line up with each other best every 0.5 s. Which pulse is "the" tempo, 120 or 240, is a question about how people hear the music, not about the signal, and no method that reads only the signal can rule out a factor of two.

## Side trip: what noise does to the flux, derived

**White noise** is a signal whose samples are independent random numbers, each drawn from the same bell curve: a hiss with the same strength at every frequency, on average. Feed the flux white noise and it does not give zero. Between two frames that share no samples, each bin rises by 3.01 dB on average. Here is why, with nothing but an integral.

In white noise, the real and the imaginary part of a bin are each a sum of many random samples times the window and the probe. Sums of many random terms spread like the bell curve (that is the central limit theorem), and here both parts have the same spread. The squared magnitude $P = |X|^2$ of two such parts is then spread **exponentially**: the chance that it is larger than a value $p$ is $e^{-p/\bar P}$, where $\bar P$ is its mean. We take this fact from probability without proof, and check it: over 2000 frames of Hann-windowed noise, bin 100 exceeds its mean in 37.0 % of the frames and twice its mean in 13.7 %, against $e^{-1} = 36.8$ % and $e^{-2} = 13.5$ %. Take $\bar P = 1$ to keep the algebra short. We write $\Pr(A)$ for the chance that $A$ is true, a number between 0 and 1, and $\mathbb E[Y]$ for the mean of a random quantity $Y$ over many draws.

Two frames that share no samples give two independent values, $P_1$ and $P_2$. The rise in decibels is $D = 10\log_{10}(P_2/P_1)$. First the chance that the ratio passes $r$. The chance that $P_1$ falls in a small interval $[p_1, p_1 + dp_1]$ is the change of $1 - e^{-p_1}$ across it, $e^{-p_1}dp_1$. For each such $p_1$, the chance that $P_2 > r p_1$ is $e^{-rp_1}$. Add over all the intervals:

$$\Pr\!\left(\frac{P_2}{P_1} > r\right) = \int_0^\infty e^{-p_1}\, e^{-r p_1}\,dp_1 = \frac{1}{1 + r}.$$

For a quantity $Y \ge 0$, the mean is the integral of the chance that it exceeds each level, $\mathbb E[Y] = \int_0^\infty \Pr(Y > u)\,du$. To see it, write $Y = \int_0^\infty [Y > u]\,du$, where $[Y > u]$ is 1 when true and 0 otherwise, and average both sides. The rectified rise $\max(0, D)$ exceeds $u > 0$ when the ratio exceeds $10^{u/10}$:

$$\mathbb E\big[\max(0, D)\big] = \int_0^\infty \frac{du}{1 + 10^{u/10}} = \frac{10}{\ln 10}\int_0^\infty \frac{dv}{1 + e^{v}} = \frac{10}{\ln 10}\,\ln 2 = 10\log_{10}2 \approx 3.01\ \text{dB},$$

with $v = u\ln 10/10$ and $\int_0^\infty dv/(1+e^v) = \big[v - \ln(1 + e^v)\big]_0^\infty = \ln 2$. The answer is the same for every bin and for any loudness of noise: 3.01 dB is a property of the exponential spread, not of the noise level.

Measured on 5 s of white noise with `n_fft` 2048, the flux is 3.03 dB with a hop of 2048, where frames share no samples, and 2.44 dB with the default hop of 512, where neighbouring frames share three quarters of their samples and so differ less.

This is what noise does to onsets. Every frame of noise rises by about 3 dB in every bin, so the flux gets a floor with random bumps of its own. A strum only rises in the bins where it ends up above the noise, so the louder the noise, the fewer bins carry its rise and the lower its peak, while the bumps stay the same. With white noise 30 dB below the strums nothing is lost. At 20 dB below, recall falls to 35 %, and at 10 dB below to 13 %, the strum at time 0 alone.

## Exercises

**1.** Redo the flux by hand for these magnitudes, with a floor 60 dB below the loudest value. Which frame is the largest? Bin B ends ten times smaller than bin A: how do their rises compare, and why?

| Magnitude | frame 0 | frame 1 | frame 2 |
|---|---|---|---|
| bin A | 0 | 10 | 10 |
| bin B | 0.01 | 0.01 | 1 |

<details markdown="1">
<summary>Solution to exercise 1</summary>

The loudest value is 10, which is 20 dB, so the floor is −40 dB. In dB, A is −40, 20, 20 and B is −40, −40, 0. The silence before the clip is at −40.

Frame 0: rises 0 and 0, flux 0 (bin B at 0.01 is exactly on the floor, so it looks like silence). Frame 1: A rises 60, B 0: flux 30. Frame 2: A 0, B rises 40: flux 20.

Frame 1 is the largest. Bin A rises 60 dB in frame 1, from the floor to 20 dB. Bin B rises 40 dB in frame 2, from the floor to 0 dB. Both start from the floor, so what counts is how far above it each one ends up. B ends 20 dB lower, so it rises 40 against 60: two thirds as much, although its amplitude is ten times smaller. Check it in Python:

```python
import numpy as np
from chordp.dsp.onsets import OnsetStrengthConfig, spectral_flux

print(spectral_flux(np.array([[0, 10, 10], [0.01, 0.01, 1]]), OnsetStrengthConfig(range_db=60)))
```

</details>

**2.** Drop the $\max(0, \cdot)$ and add up the flux of bin $k$ over all the frames of a clip. Show that the sum depends only on the last frame. What does that say about a note that rises and fades back to the floor before the clip ends, and why does the flux need the rectification?

<details markdown="1">
<summary>Solution to exercise 2</summary>

With lag 1 the sum telescopes:

$$\sum_{m=0}^{M-1}\big(L[k,m] - L[k,m-1]\big) = L[k, M-1] - L[k, -1] = L[k, M-1] - F,$$

because every intermediate term appears once with a plus and once with a minus. The silence before the clip is the floor $F$.

A note that rises and then fades back to the floor has a sum of zero: its fall cancels its rise exactly. The same cancellation happens inside one frame, between bins. When one note is muted in the frame where another starts, the first one's bins fall and the second one's rise, and the raw average over bins adds the two: the fall eats the rise. On the bench clips this hardly matters for the strum peaks (19.2 dB with or without rectification), because the old chord fades out in other frames than the ones where the new one rises. It matters for everything else: the curve dips below zero at every fade, and an onset is only ever measured against what is fading at the same moment. With the rectification only the rises count, and a fade, wherever it is, adds nothing.

</details>

**3.** Frames of 1024 samples with a hop of 256, at 22 050 Hz, with `center` padding. A strum starts at 0.5 s. Which is the first frame that holds it? Give its time with the frame center, with our rule and with librosa's, and the error of each.

<details markdown="1">
<summary>Solution to exercise 3</summary>

The strum is sample 11 025. Frame $m$ covers samples $256m - 512$ to $256m + 512$, so it holds sample 11 025 when $256m + 512 > 11\,025$: $m > 41.07$, so frame 42.

Its center is at $42\cdot256/22\,050 = 0.4876$ s, 12.4 ms early. Our time is the first sample new since frame 41: $(41\cdot256 + 512)/22\,050 = 0.4992$ s, 0.8 ms early. librosa's is the last new sample, $(42\cdot256 + 512)/22\,050 = 0.5108$ s, 10.8 ms late. The center is $N/2 - H = 256$ samples, 11.6 ms, before our time, as the formula says.

</details>

**4.** (a) Pick the onsets of $0,\ 2,\ 1.8,\ 0,\ 0,\ 2,\ 0,\ 0.4,\ 0$ by hand, with the windows of the example (peak: one frame each side; mean: two each side; $\delta = 0.1$; wait one frame). (b) Do it again with the peak window reduced to the frame itself and a wait of zero. What changes, and why is the first setting the better one for strums? (c) Now the default picker at 22 050 Hz and hop 512. A clip's first strum, from silence, peaks at 30 dB of flux, and the curve's minimum is 0. A later soft strum makes a single frame of flux $p$ dB, with zeros in the four frames on each side. What is the smallest $p$ that is found? In a real clip the ringing chord keeps the local mean of the scaled curve near 0.038: what is the smallest $p$ then, and which columns of the soft-strum table would you predict to be missed?

<details markdown="1">
<summary>Solution to exercise 4</summary>

Scaled: $0, 1, 0.9, 0, 0, 1, 0, 0.2, 0$.

First setting. Frame 1 is the largest of frames 0 to 2, and the mean of frames 0 to 3 is $0.475$, so its threshold is $0.575$: an onset. Frame 2 is not a local peak (frame 1 is larger). Frame 5: largest of 4 to 6, mean of 3 to 7 is $0.24$, threshold $0.34$: an onset. Frame 7: $0.2$ is the largest of 6 to 8, but the mean of 5 to 8 is $0.3$, threshold $0.4$: no. Onsets: frames 1 and 5.

Second setting. Every frame is a local peak of itself. Frame 1 passes as before. Frame 2: $0.9$ against the mean of frames 0 to 4, $0.38$, plus 0.1: it passes too. So does frame 5. Frame 7 still fails. Onsets: 1, 2 and 5.

Frames 1 and 2 are one event spread over two frames, as a strum is when its rise lasts more than one frame. The peak window and the wait keep the curve from reporting it twice.

(c) The soft frame scales to $p/30$. With $c = d = 4$ frames, the mean window holds 9 frames, the soft one and 8 zeros, so the local mean is $p/270$. The frame is found when $p/30 \ge p/270 + 0.07$, that is $p \cdot 8/270 \ge 0.07$: $p \ge 2.36$ dB. With a local mean of 0.038 the bar is $p/30 \ge 0.108$: $p \ge 3.24$ dB. The table's medians are 6.9 dB at −20 dB and 2.8 dB at −30 dB, so you would predict the −20 dB strums found and most of the −30 dB ones missed, and the −40 dB ones (1.1 dB) all missed. The experiments of "In this project" measured recall of 100 %, 56 % and 50 % (every soft one missed) for every other strum 20, 30 and 40 dB softer: at −30 dB the peaks range from 2.0 to 3.9 dB, around the bar, so some are found.

</details>

**5.** At 22 050 Hz with the default picking windows, what is the shortest time between two onsets that the picker can report, with a hop of 512, of 256 and of 128? A strum with strings 25 ms apart: can any frame length split it at these hops?

<details markdown="1">
<summary>Solution to exercise 5</summary>

After an onset at frame $n$ the picker skips $w$ frames, so the next onset is at frame $n + w + 1$ or later, $(w+1)H/f_s$ seconds away. The wait of 30 ms becomes $w = $ round$(0.03 f_s/H)$ frames:

| Hop | frames per second | $w$ | shortest gap |
|---|---|---|---|
| 512 | 43.07 | round(1.29) = 1 | 2 hops = 46.4 ms |
| 256 | 86.13 | round(2.58) = 3 | 4 hops = 46.4 ms |
| 128 | 172.3 | round(5.17) = 5 | 6 hops = 34.8 ms |

Strings 25 ms apart are closer than all three, so at these hops the picker merges them, whatever the frame does. To split them you would need a shorter wait as well as a short frame.

</details>

**6.** The loudest bin of a clip has magnitude 1. Between two partials, one bin holds only hiss: 0.0002 in a frame and 0.0006 in the next. In another bin a quiet string starts in that same next frame, going from the hiss level, 0.0002, to 0.005. What does each bin add to the rise of that frame with the 80 dB floor, and with a floor only 60 dB below the peak? What does raising the floor trade?

<details markdown="1">
<summary>Solution to exercise 6</summary>

In dB, $0.0002$ is $-74.0$, $0.0006$ is $-64.4$ and $0.005$ is $-46.0$.

With the 80 dB floor at −80 dB, all three values are above it. The hiss rises $-64.4 - (-74.0) = 9.5$ dB, and the string rises $-46.0 - (-74.0) = 28.0$ dB. The hiss's random change is a third of the string's rise.

With the floor at −60 dB, both hiss values sit on the floor and add nothing. The string now starts from −60 and rises only 14.0 dB.

A higher floor silences the jitter of the hiss, but it also halves the rise of a quiet string, and a string that ends below −60 dB would vanish altogether. The floor is a trade between noise and sensitivity. The 80 dB default keeps quiet strings and lets a little hiss through. That works on clean clips. With real noise it does not.

</details>

**7.** (Python.) Write a function that finds the tempo of a clip from its onset times, not from the autocorrelation. Test it on twelve strums 0.4 s apart:

```python
import sys

sys.path.insert(0, "docs/learn/09-onset-detection/examples")
from experiments import detect, strums

times = [0.4 * i for i in range(12)]
y = strums(times, seed=3)
```

`detect` returns the onset times in seconds, as a numpy array. Why use the median of the gaps between onsets, and not their mean?

<details markdown="1">
<summary>Solution to exercise 7</summary>

```python
import numpy as np

found = detect(y)
gaps = np.diff(found)
print(len(found), 60 / np.median(gaps))
```

It finds 12 onsets, and the median gap gives 152.0 BPM for 150. The onsets sit on the frame grid, so the gaps are 17 or 18 hops, 0.395 or 0.418 s, and never exactly 0.4.

The median ignores a few bad gaps. A missed strum makes one gap twice as long, and an extra onset splits one gap into two short ones. The mean moves with every such mistake, and the median does not, as long as most gaps are right. Delete the sixth onset: the mean gap becomes 0.439 s, 136.7 BPM, while the median stays at 152.0.

</details>

## In this project

**Two stages, each with a Protocol.** `OnsetStrength` turns a magnitude spectrogram into one value per frame, and `OnsetPicking` turns that curve into frame indices. Each has a frozen config (`OnsetStrengthConfig`, `OnsetPickingConfig`), our implementation and a librosa adapter in [`reference/librosa_onsets.py`](https://github.com/urielsv/ChordP/blob/main/reference/librosa_onsets.py). `detect_onsets` takes the STFT and both stages as arguments, and the debugger's pickers swap any of them.

Choices, with their alternatives:

- **The strength takes magnitudes, not audio.** A later stage can then feed it another transform, such as the constant-Q transform of chapter 08, and the time of a frame stays in one function, `flux_times`.
- **The log with a floor, not $\log(1 + \gamma|X|)$.** Many texts compress with $\log(1 + \gamma|X|)$ (Müller, Böck et al.). It behaves like the magnitude itself for values well below $1/\gamma$ and like a logarithm above, so it needs no floor. Ours is in plain decibels so that the numbers mean something, and the floor does the same job.
- **The frames before the clip are silence.** librosa leaves the first `lag` values at 0. Every bench clip starts with a strum at time 0, and with librosa's choice frame 0 has no rise and that strum is found late or not at all.
- **The mean over linear-frequency bins.** librosa's own default first maps the spectrum to 128 mel bands, which are spaced more like the ear's. The A/B test feeds librosa our linear STFT, so the mel bands are not compared.
- **librosa's picking rule and defaults.** Our picker is the rule of Böck, Krebs and Schedl (2012), as in librosa, with the defaults its authors found by a large search. They were not tuned on the bench.
- **Windows rounded to the nearest frame.** librosa rounds down. At its default hop both give the same frames, but at a hop of 1024 rounding down makes the 30 ms windows zero frames: every frame is then the largest in its window, and one rise gives several onsets.
- **Our time, not librosa's.** librosa gives each value the time of the right edge of its frame, one hop after ours. On the bench that would make the mean error about +18 ms instead of −4.9 ms.

**The A/B tests.** The adapter calls `librosa.power_to_db` with our floor and `librosa.onset.onset_strength` with `center=False` and `max_size=1`, after putting `lag` silent frames in front. The largest difference over random spectrograms and real strums is $7.1\cdot10^{-15}$ dB, on values up to 40 dB: the same sums added in another order. The test allows $10^{-9}$ dB. librosa's `center=True` shifts the curve by `n_fft // (2 hop)` frames, which belongs to the time of a frame and not to the strength, so it is tested separately: past the first frames, librosa's time is always one hop after ours. The two pickers return the same frames on 20 random curves. All of it is in [`tests/test_onsets.py`](https://github.com/urielsv/ChordP/blob/main/tests/test_onsets.py).

**On the bench.** `uv run python -m bench.onsets bench.detectors:spectral_flux_onsets` scores the detector against the first note of each strum, within ±50 ms. At the defaults, on all 72 strums: recall 100 %, precision 100 %, mean error −4.9 ms, median −4.6 ms, largest 10.8 ms. Every seed gives the same table, because every bench strum starts on a whole second. Other settings, on seed 0:

| Setting | Recall | Precision | Mean error |
|---|---|---|---|
| `n_fft` 512, hop 128 | 100 % | 84.7 % (13 extra: strings split) | −1.7 ms |
| `n_fft` 1024, hop 256 | 100 % | 100 % | −3.6 ms |
| `n_fft` 2048, hop 512 (default) | 100 % | 100 % | −4.9 ms |
| `n_fft` 4096, hop 1024 | 100 % | 100 % | −6.2 ms |
| `n_fft` 4096, hop 256 | 100 % | 100 % | +5.4 ms |
| lag 2 | 100 % | 100 % | −3.9 ms |
| lag 3 | 100 % | 63.2 % | −3.3 ms |
| lag 4 | 100 % | 60.5 % | −1.3 ms |

A lag of 3 or more keeps the rise of one strum for several frames, and with a peak window of one frame the picker reports some strums two or three times. Larger lags need a wider peak window.

**Where it breaks.** The bench is easy: no noise, every strum as loud as the others, strums 1 s apart and strings 10 to 30 ms apart. [`examples/experiments.py`](examples/experiments.py) builds clips for one question each, 48 strums per row, with the strum times moved off the frame grid:

| Condition | Recall | Precision |
|---|---|---|
| every other strum 20 dB softer | 100 % | 100 % |
| every other strum 30 dB softer | 56 % | 100 % |
| every other strum 40 dB softer | 50 %, every soft one missed | 100 % |
| white noise 30 dB below the strums | 100 % | 100 % |
| noise 20 dB below | 35 % | 100 % |
| noise 10 dB below | 13 % | 100 % |
| noise 40 dB below, starting 0.5 s before the first strum | 100 % | 89 %: the noise starting is an onset |
| strings 40 ms apart | 100 % | 100 % |
| strings 50 ms apart | 100 % | 64 % |
| strings 60 ms apart | 100 % | 28 % |
| strums 200 ms apart, strings 20 ms apart | 100 % | 100 % |
| strums 150 ms apart, strings 20 ms apart | 50 % | 100 % |
| strums 150 ms apart, strings 10 ms apart | 100 % | 100 % |

These are limits, stated and left in place. Soft strums and noise both come from the single scale and the fixed $\delta$. A threshold that follows the recent level of the curve instead of the whole clip, or a flux that ignores bins near the noise level, would attack them, at the cost of new parameters. Strums 150 ms apart fail when each strum's strings take 80 ms to arrive: the strings then come almost evenly, every 20 ms with a pause of 70 ms between strums, and the first string of a strum adds one string's rise, about 3 dB, no more than the strings before it. Against a scale set by the first strum, 31 dB, that is under the threshold. With strings 10 ms apart, a strum's strings arrive within one or two frames and their rises add up.

**The end of the clip.** The last frames reach into the zeros after the clip. If the clip still sounds there, the jump to zero is a click that spreads over every bin, and the flux rises: the end of a clip looks like an onset. So the picker only gets the frames whose window ends inside the clip. The cost is that a real strum in the last few frames is lost too. At the defaults, a strum 10 ms before the end is found in 25 % of tries, 20 ms before in 75 %, and from 30 ms on always.

**Strings merged, by gap and frame length.** The number of onsets for one E major strum, at hop 256 (the debugger's "strum delay" is the gap):

| Gap between strings | 10 ms | 20 ms | 30 ms | 40 ms | 50 ms | 60 ms | 80 ms | 100 ms |
|---|---|---|---|---|---|---|---|---|
| `n_fft` 512 | 1 | 1 | 3 | 3 | 5 | 6 | 6 | 6 |
| `n_fft` 1024 | 1 | 1 | 2 | 3 | 6 | 6 | 6 | 6 |
| `n_fft` 2048 | 1 | 1 | 1 | 1 | 1 | 4 | 6 | 6 |
| `n_fft` 4096 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |

Below 46 ms the picker's minimum distance keeps the counts low at every frame length; above it the frame decides.

**The debugger panel.** "onsets" has pickers for the STFT, the strength and the picking, and number flags for the lag, the floor, $\delta$, both peak windows, both mean windows and the wait. It follows the zoom of the waveform and spectrogram. `show-onsets=off` hides it, and a hidden panel computes nothing.

**Figures.** They are built in [`debugger/figures/onsets.py`](https://github.com/urielsv/ChordP/blob/main/debugger/figures/onsets.py):

```bash
uv run python -m debugger.export onset-detection --seed 0
uv run python -m debugger.export strum-merging --seed 0
uv run python -m debugger.export flux-frame-time --seed 0
uv run python -m debugger.export string-rise --seed 0
uv run python docs/learn/09-onset-detection/examples/experiments.py   # the tables, about 20 s
uv run pytest docs/learn/09-onset-detection
```

## What goes wrong

- **Using the frame centers as onset times.** Every onset is $N/2 - H$ early. Nothing looks wrong in a plot; the score just gets worse, and no threshold repairs it.
- **Taking the flux of plain magnitudes.** A string ten times softer counts ten times less, and the quiet strings of a strum or a soft strum disappear next to a loud one.
- **No floor.** Near-silent bins jitter by tens of decibels between frames, and the flux of silence looks like a busy passage.
- **No rectification.** Every fade becomes a negative spike, and the sum over a note is zero (exercise 2).
- **Counting the end of the clip as a strum.** With `center` padding, a clip that still sounds at its last sample ends in a click. Drop the frames whose window runs past the end, and accept losing a strum in the last 30 ms.
- **Reading 100 % on the bench as "onsets are solved".** Noise 20 dB below the strums, or a strum 30 dB softer than its neighbour, is enough to miss half of them.
- **Changing `n_fft` and the hop together and blaming the frame.** At the default hop of `n_fft / 4`, a 4096 frame comes with a 46 ms hop, and the 30 ms wait alone then keeps onsets 93 ms apart. Fix the hop to see what the frame does.

## Summary

- The spectral flux measures, frame by frame, how much of the log spectrum got louder: rises in decibels, falls counted as zero, averaged over the bins.
- Decibels with a floor make a soft string rising out of silence count almost as much as a loud one, but a soft strum right after a loud one rises little, and the single scale of the picker then hides it.
- The picker keeps the first frame of each rise that stands $\delta$ above the local mean, with a wait after each, so a strum is one onset and close strings are merged.
- A flux value stands for the block of new samples its frame adds, and gets the time of its first sample. The frame center would put every onset 23 ms early.
- Strings merge into one onset when they are closer than the picker's wait allows, about 46 ms, or than the frame can separate, about 50 ms at `n_fft` 2048.

The flux reacts to the attack of each strum, the short noisy burst where the pick hits the strings. The next chapter separates that attack from the strings that ring after it, using median filters on the spectrogram ([#53](https://github.com/urielsv/ChordP/issues/53)).

## Where to go next

Start here:

- *Video, 23 min.* Alexander Lerch, Georgia Tech, [Intro to Audio Content Analysis: Module 6.1, Onset Detection](https://mediaspace.gatech.edu/media/Intro+to+Audio+Content+AnalysisA+Module+6.1+-+Onset+Detection/1_dj90p5ns). A lecture on the same two steps, a novelty function and then peak picking. Its [slides](https://github.com/alexanderlerch/ACA-Slides/blob/2nd_edition/09-03-ACA-Temporal-Onsets.tex) also separate three onset times, when the string is struck, when the sound can first be measured and when a listener hears it start, a distinction this chapter skips because the synth gives the first exactly.
- *Notebook.* Müller, FMP Notebooks, [Onset Detection](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C6/C6S1_OnsetDetection.html) and [Spectral-Based Novelty](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C6/C6S1_NoveltySpectral.html). The spectral flux on a real recording, in Python, step by step. It compresses with $\log(1 + \gamma|X|)$ instead of decibels with a floor, and calls the onset strength a *novelty function*. The free companion of section 6.1 of Müller, [*Fundamentals of Music Processing*](https://doi.org/10.1007/978-3-030-69808-9), 2nd edition, 2021 (paywalled).

Going deeper:

- *Paper.* Bello, Daudet, Abdallah, Duxbury, Davies and Sandler, [A Tutorial on Onset Detection in Music Signals](https://doi.org/10.1109/TSA.2005.851998), IEEE Transactions on Speech and Audio Processing, 2005 (paywalled; [free copy at Boston University](https://www.cs.bu.edu/faculty/snyder/cs583/Literature%20and%20Resources/bello_onset_tutorial.pdf)). Section I-A tells onsets from attacks and transients, section III-A covers the spectral detection functions, and section IV-B why a large peak can mask a small neighbour under a mean threshold, and why a median helps.
- *Paper.* Böck, Krebs and Schedl, [Evaluating the Online Capabilities of Onset Detection Methods](https://www.cp.jku.at/research/papers/Boeck_etal_ISMIR_2012.pdf), ISMIR 2012. Section 2.3.4 is our picker, with its three conditions. It also reports onsets one frame later than detected, because their detector fired a frame before the annotated onset: the question of this chapter's frame time, settled by measuring.
- *Documentation.* librosa 0.11, [`librosa.onset.onset_strength`](https://librosa.org/doc/0.11.0/generated/librosa.onset.onset_strength.html). The `center` argument and its shift by `n_fft // (2 hop)` frames. Its default spectrum is mel bands in dB.
- *Video, 25 min.* Alexander Lerch, Georgia Tech, [Intro to Audio Content Analysis: Module 6.2, Tempo and Beat Detection](https://mediaspace.gatech.edu/media/Intro+to+Audio+Content+AnalysisA+Module+6.2+-+Tempo+and+Beat+detection/1_6ysh9lae). The next lecture of the same course, from onsets to tempo and beats: the subject of the second side trip.
- *Notebook.* Müller, FMP Notebooks, [Autocorrelation Tempogram](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C6/C6S2_TempogramAutocorrelation.html). The autocorrelation of the side trip, computed over time so that the tempo can change.

Original source:

- *Paper.* Hirsh, [Auditory Perception of Temporal Order](https://doi.org/10.1121/1.1907782), Journal of the Acoustical Society of America, 1959 (paywalled). The two thresholds of the first side trip: a few milliseconds to hear two sounds, 15 to 20 ms to hear their order.
