# 11. The harmonic series and octave ambiguity

Play the open A string together with the A at the second fret of the G string. That is A2 and A3, one octave apart. Now play the open A alone. The second sound is thinner, but nothing in it is missing in an obvious way: every frequency that the high A brings was already sounding inside the low one.

So how could a program tell that there were two notes the first time and one the second? This chapter builds a method that finds several notes in one spectrum, and follows it to the place where it breaks.

## Before you start

You need:

- the magnitude spectrum of [chapter 04](../04-dft-fft-and-phasors/README.md), and from [chapter 05](../05-windows-and-spectral-leakage/README.md) that a window turns each sine into a bump a few bins wide;
- the partials of a string from [chapter 07](../07-string-physics-and-karplus-strong/README.md): partial $n$ is close to $n$ times the frequency of the note, a little sharper on a stiff string;
- note names and cents ([chapter 01](https://github.com/urielsv/ChordP/issues/60)). One fret is 100 cents and one octave is 1200. The distance in cents between two frequencies is $1200\log_2(f_2/f_1)$.

After this chapter you can:

- say which partials two notes share, from the ratio of their frequencies;
- find two notes in a list of peaks by hand, by scoring, cancelling and stopping;
- explain why an octave can be invented, and why it can be missed;
- say what each setting of the method trades away;
- give two performances that no method could tell apart from one spectrum.

Three sections are marked **Side trip**. The rest of the chapter doesn't need them.

## The idea

### A note is a ladder

Ask of a spectrum "where are the tall peaks?" and one string gives a dozen answers. The peaks of a string are not independent, though. They stand on a ladder with equal steps: 110, 220, 330 Hz and so on for A2. This is the **harmonic series** of 110 Hz, and one number, the size of the step, explains all of them.

So we ask another question: *if a note were playing at this frequency, how much of the spectrum would it explain?* Pick a frequency, walk up its ladder, and add up what you find near each step. The total is the **salience** of that frequency. We compute it for every pitch a guitar can play. Each of those pitches is a **candidate**. This way of scoring is called **harmonic summation**.

The best candidate becomes a note. Then we take its partials out of the spectrum, which is called **cancellation**, and ask again with what is left. We stop when the next note explains too little to be believed.

### When ladders share steps

The trouble begins where two ladders have steps at the same height. The figure puts the partials of A2 on top, and below them those of five notes that can sound with it. Filled circles lie on a partial of A2. Look for the rows that have no open circle.

![Six rows of circles along a frequency axis from 110 to 1320 Hz. A2 has a circle at every multiple of 110 Hz. For E3 every second circle is filled, for D3 every third, for C sharp 3 every fourth. In the rows of A3 and E4 all circles are filled.](../../figures/11-harmonic-series-and-octave-ambiguity/partial-ladders.png)

E3 has half of its partials to itself. If someone plays it, peaks appear at 165 and 495 Hz, where A2 has nothing, and nobody can miss them. D3 and C#3 are even easier.

A3 has no partial of its own. When it joins A2, **no new peak appears**: some of the old ones get taller. That is all the evidence there will ever be. E4, three times the frequency of A2, has the same problem, but it touches only one in three partials of A2. The octave touches one in two, and starts with the second, which is usually one of the strongest.

This is called **octave ambiguity**, and it can go wrong in two ways:

- **An invented octave.** One string sounds, its even partials are strong, and we report the octave as a second note.
- **A missed octave.** Two strings sound, and we take the taller peaks for the character of a single one.

Being stricter against one of these mistakes makes the other more common. Most of what follows is about where to stand between them.

## An example by hand

### Two notes with a fifth between them

Our guitar has very simple strings: four partials, and partial $n$ has $1/n$ of the height of the first. Someone plays A2 with height 24 and E3 with height 18. E3 is a **fifth** above A2, which means that their frequencies are in the ratio 3:2:

| Peak (Hz) | from A2 | from E3 | what we see |
|---|---|---|---|
| 110 | 24 | | **24** |
| 165 | | 18 | **18** |
| 220 | 12 | | **12** |
| 330 | 8 | 9 | **17** |
| 440 | 6 | | **6** |
| 495 | | 6 | **6** |
| 660 | | 4.5 | **4.5** |

At 330 Hz both strings have a partial, the third of A2 and the second of E3, and we see a single peak. (We add the heights as if the two sines were in step. In a real recording they can also work against each other, which is one more reason not to trust a shared peak.)

Now forget the two middle columns. We have seven peaks and don't know how many notes there are.

**Round 1: score.** The salience of a candidate adds the peaks at 1, 2, 3 and 4 times its frequency, divided by 1, 2, 3 and 4. The division says that we trust the high partials less; the math section gives a better reason. For A2:

$$\frac{24}{1} + \frac{12}{2} + \frac{17}{3} + \frac{6}{4} = 37.17.$$

For the candidate at 220 Hz the steps are 220, 440, 660 and 880 Hz: $12 + 6/2 + 4.5/3 + 0 = 16.5$. The same sum for six candidates gives the first row of the next table. (The other two rows come later.)

| Candidate | A1, 55 Hz | A2, 110 | E3, 165 | A3, 220 | E4, 330 | A4, 440 |
|---|---|---|---|---|---|---|
| Round 1 | 21.0 | **37.17** | 29.62 | 16.5 | 19.25 | 6.0 |
| Round 2 | 7.5 | 7.9 | **26.79** | 9.75 | 13.58 | 4.5 |
| Round 3 | 1.5 | 6.01 | 5.01 | **9.38** | 7.35 | 4.5 |

A2 wins. Note the 21 at A1. Nobody played it, and there is no peak at 55 Hz. Yet A2 and E3 are its second and third partials, and a side trip will show that your ear notices too.

**Round 1: cancel.** We can't simply delete the partials of A2, because part of the peak at 330 Hz belongs to E3. So we take a share of each: all of the first partial, half of the second, a third of the third, a quarter of the fourth. It is the weight we scored it with. The peak at 330 Hz goes from 17 to 11.33.

**Round 2.** With the peaks that are left, E3 wins with 26.79. Is it a note, or crumbs of the first one?

**The stop rule.** Add up the saliences found so far and divide by the number of notes, raised to a power a little below 1. We use 0.67. (The math section says what the power does, and "In this project" where the value comes from.)

$$\begin{aligned}
S(1) &= \frac{37.17}{1} = 37.17,\\[8pt]
S(2) &= \frac{37.17 + 26.79}{2^{0.67}} = 40.20,\\[8pt]
S(3) &= \frac{37.17 + 26.79 + 9.38}{3^{0.67}} = 35.1.
\end{aligned}$$

The score went up with the second note, so we keep it. It goes down with the third, A3, so we drop that one and stop. The answer is A2 and E3.

The figure shows what the method worked with. The middle panel is what round 2 sees: look at how much of 220 and 440 Hz, which belong only to A2, is still there.

![Three bar charts of the seven peaks. In the first, the peak at 330 Hz is stacked from both strings. In the second, after cancelling A2, the peak at 110 Hz is gone, 165 Hz is still 18 and 330 Hz is 11.3. In the third, the remaining peaks are all 6 or less.](../../figures/11-harmonic-series-and-octave-ambiguity/two-notes-by-hand.png)

### One string, and its octave

Now A2 alone: peaks 24, 12, 8 and 6. Its salience is 34.17. After cancelling, 6 is left at 220 Hz, 5.33 at 330 and 4.5 at 440, and the best candidate is A3:

$$6 + \frac{4.5}{2} = 8.25, \qquad S(2) = \frac{34.17 + 8.25}{2^{0.67}} = 26.7 < 34.17.$$

It is rejected, and rightly. But look at who came second: the octave. The leftovers of a string are always arranged like its octave.

And with both played, A2 and A3 with height 24 each? The peaks are 24, 36, 8, 18, 8 and 6, at 110, 220, 330, 440, 660 and 880 Hz. The first note is A2 with 49.17. After cancelling, A3 has 28.92, and

$$S(2) = \frac{49.17+28.92}{2^{0.67}} = 49.08 < 49.17.$$

Rejected by a hair. The second string was as strong as the first, and we lost it. With E3, at height 18, there was no doubt at all.

## The math

### Which partials coincide

Call $f_0$ the frequency of the lower note, and $\frac pq f_0$ that of the upper one, with $p/q$ in lowest terms: $3/2$ for E3 over A2, $2/1$ for the octave. Partial $m$ of the upper note is at $\frac{mp}{q}f_0$. It falls on a partial of the lower note when $mp/q$ is a whole number. Since $p$ and $q$ have no common factor, that means that $q$ divides $m$. So:

> One in every $q$ partials of the upper note is shared.

For the fifth $q = 2$, and half of them are shared. For the octave $q = 1$, and all are. The same is true at 3:1 and 4:1, and every other whole ratio.

### What an ideal string scores

Take a string with partials of height $a/n$, without an end, and score with weights $1/n$. Its own salience is

$$\sum_{n=1}^{\infty} \frac1n\cdot\frac an = a\,Z, \qquad Z = \sum_{n=1}^{\infty}\frac1{n^2}.$$

The series converges, and its value is $Z = \pi^2/6$, but we won't need it. What does the wrong candidate at $\frac pq f_0$ get? Its harmonic $m$ meets a partial of the string when $q$ divides $m$. Write $m = qk$, and it is partial $n = pk$:

$$\sum_{k=1}^{\infty} \frac{1}{qk}\cdot\frac{a}{pk} = \frac{1}{pq}\cdot a\,Z.$$

So the wrong candidate scores exactly $1/(pq)$ of the right one:

| Candidate | 2:1, octave above | 1:2, octave below | 3:1 | 3:2, fifth | 4:3 | 5:4 |
|---|---|---|---|---|---|---|
| Its salience, against the true note | 1/2 | 1/2 | 1/3 | 1/6 | 1/12 | 1/20 |

The octaves are the strongest wrong answers, one on each side. The two halves have different causes. The octave above explains half of the partials and pays nothing for the rest. The octave below explains all of them, but as its harmonics 2, 4, 6…, and its odd harmonics find nothing.

**This is why the weights must fall with $n$.** With equal weights, the octave below would collect every partial of the string and tie with the true note, as would 1:3 and 1:4. Falling weights charge a candidate for the steps of its ladder that are empty.

After cancelling, the leftover of partial $n$ is $\frac an\left(1-\frac1n\right)$. Harmonic $k$ of the octave above finds partial $n = 2k$, so its share of the first salience is now

$$\frac1Z\sum_{k=1}^{\infty}\frac1k\cdot\frac1{2k}\left(1-\frac1{2k}\right) = \frac12 - \frac1{4Z}\sum_{k=1}^{\infty}\frac1{k^3} \approx 0.32.$$

(The last sum has no simple formula. We added it up with a computer: 1.202.)

### When to stop

The score after $j$ notes, with saliences $s_1, s_2, \dots$, is

$$S(j) = \frac{s_1 + s_2 + \dots + s_j}{j^{\,\gamma}},$$

and the search ends at the first note that does not raise it. The exponent $\gamma$ (gamma) says how much a new note must bring. For the second one, $S(2) > S(1)$ means

$$\frac{s_1+s_2}{2^\gamma} > s_1 \quad\Longleftrightarrow\quad \frac{s_2}{s_1} > 2^\gamma - 1.$$

With $\gamma = 0.67$ the second note needs 0.591 of the salience of the first. At $\gamma = 0$ any note is welcome. At $\gamma = 1$, $S$ is the average, a later note never raises it, and there is always one note.

Now the two mistakes are two numbers on the same scale. The ideal string leaves an octave of 0.32, safely below 0.591. The played octave of the example reaches 0.588 and falls below it too. A smaller $\gamma$ would accept it, and with it the leftovers of any string whose upper partials are stronger than $1/n$. That is not a defect of this formula. **One spectrum doesn't say how strong the even partials of a string should be**, and exercise 7 turns this into two performances with the same spectrum.

### Where exactly is a peak?

The method compares peaks with multiples of $f_0$, so it needs their frequencies. The bins of an FFT are too coarse for that: with 8192 samples at 22 050 Hz they are 2.7 Hz apart, which is 56 cents at the low E. The largest bin alone can be half of that off.

The neighbours of the largest bin know more. Call $a$, $b$ and $c$ the *logarithms* of the magnitudes at bins $k-1$, $k$ and $k+1$, where $k$ is the largest. If the peak is halfway to bin $k+1$, then $c$ is as high as $b$. If it is exactly on $k$, then $a = c$. In between, draw the parabola through the three points, with $x$ counted in bins from $k$:

$$y(x) = b + \frac{c-a}{2}\,x + \frac{a - 2b + c}{2}\,x^2.$$

(Put in $x = -1, 0, 1$ to check it.) Its derivative is zero at the top, so the peak is at

$$\delta = \frac{a-c}{2\,(a-2b+c)}$$

bins from $k$. With $a = 2$, $b = 3$, $c = 2.5$ that is $\delta = 1/6$, towards the higher neighbour.

Why the logarithm? Any smooth peak looks like a parabola close enough to its top, by Taylor's formula, but our three points reach a whole bin to each side. The bump of a Hann window is close to a bell curve, $e^{-cx^2}$, whose logarithm is a parabola *everywhere*. So on a logarithmic scale the fit stays good across the three bins. The next figure measures the result on 1000 sines between 80 and 1320 Hz.

![Error in cents of the frequency of a tone against its frequency. The largest bin alone makes saw teeth of up to 28 cents at the low E, shrinking towards high notes. With the parabola the points lie on zero, at most 0.9 cents away.](../../figures/11-harmonic-series-and-octave-ambiguity/peak-interpolation.png)

The largest bin is wrong by up to 28 cents. The parabola is never wrong by more than 1, at the cost of one division.

This doesn't make two notes easier to separate. If two sines are closer than the main lobe of chapter 05 is wide, there is one bump, and the parabola locates the top of the mixture with great precision and no meaning.

### Real strings are not exact

The partials of a stiff string lie about $865\,B n^2$ cents above $n f_0$, with $B$ the stiffness of the string. (Chapter 07 has $n^2-1$, because it measures from the first partial.) So "near $n f_0$" needs a **partial tolerance**. We use 35 cents. It can't be much larger, because the steps of a ladder get closer on a scale of cents: between partials 19 and 20 there are only 89 cents, and past partial 25 a window of ±35 cents already reaches halfway to the next one.

## The code

The method fits in three short functions, in [`examples/two_notes.py`](examples/two_notes.py). A spectrum is a dictionary from frequency to height:

```python
def salience(peaks, f0, harmonics=4):
    return sum(peaks.get(n * f0, 0.0) / n for n in range(1, harmonics + 1))


def cancel(peaks, f0, harmonics=4):
    left = dict(peaks)
    for n in range(1, harmonics + 1):
        if n * f0 in left:
            left[n * f0] *= 1 - 1 / n
    return left
```

The search repeats them, and stops when $S$ does not rise:

```python
def find_notes(peaks, candidates, gamma=0.67):
    notes = []
    total = best_score = 0.0
    while len(notes) < len(candidates):
        free = [f for f in candidates if f not in notes]
        f0 = max(free, key=lambda f: salience(peaks, f))
        total += salience(peaks, f0)
        score = total / (len(notes) + 1) ** gamma  # S(j)
        if score <= best_score:
            break
        notes.append(f0)
        best_score = score
        peaks = cancel(peaks, f0)
    return notes
```

`max(..., key=...)` returns the element with the largest value of the function, here the candidate with the largest salience.

The version of the project, [`src/chordp/pitch/notes.py`](https://github.com/urielsv/ChordP/blob/main/src/chordp/pitch/notes.py), has the same loop. It adds what real spectra need: the peaks and their parabola, the tolerance, other weights, and a test for noise. "In this project" goes through them.

## Try it

### One sound or two?

```bash
uv run python docs/learn/11-harmonic-series-and-octave-ambiguity/examples/make_sounds.py
```

This writes a few WAV files into `sounds/`. Four of them hold two notes each: `pair-octave` (2:1), `pair-fifth` (3:2), `pair-major-third` (5:4) and `pair-tritone` (half an octave, $\sqrt2$, no simple ratio). Have somebody play them for you in any order, and say after each whether it is *one* sound or *two*. Then listen to `octave-late`, where the upper note starts 0.4 s after the lower, and `octave-sharp`, where it is 30 cents too high. Which of the six do you expect to hear as one?

<details markdown="1">
<summary>What you should hear</summary>

Most people hear the octave as one sound more often than the others. The first side trip has the measurements, and you are allowed to disagree with them.

In the other two octaves the second note comes forward. In one it has a beginning of its own, and in the other its partials no longer fall on those of the first. You may also hear that one wobble about four times per second: those are the beats of [chapter 02](https://github.com/urielsv/ChordP/issues/60), between 220 and 223.8 Hz. Your ear uses both clues. The method of this chapter looks at one averaged spectrum and uses neither.

</details>

### Watch the octave

Start the debugger, open this address, and go to the "notes" panel. It shows an A2 alone, one round of the method at a time. In the address, `1:0` means string 1, fret 0, and string 0 is the low E.

```bash
uv run python -m debugger
# http://127.0.0.1:8050/?synth=additive&chord=1:0
```

The debugger runs the version of the project, whose weights are not $1/n$, so its saliences are not those of the example. The rule for a second note is the same, more than 0.591 of the first. The panel prints the saliences, and you do the division.

Write down what you expect from each change, and then make it, always starting from this address:

1. Add the A3: `chord=1:0,3:2`.
2. A2 alone again, with "Notes: stop exponent" at 0.5.
3. A2 alone, with `synth=karplus-strong`.
4. The open E major, `chord=0:0,1:2,2:2,3:1,4:0,5:0`: E2, B2, E3, G#3, B3 and E4. Which strings will be missing?

<details markdown="1">
<summary>What you should see</summary>

Alone, A2 is found with 1.09. A3 comes second with 0.56, a ratio of 0.51, and is rejected. The ideal string left 0.32. The project takes the square root of the heights, which makes the weak partials count more.

1. Both are found: 0.91 against 1.23 is 0.74. For the same reason, the octave that the example lost by a hair is found here.
2. $2^{0.5}-1 = 0.41$ is less than 0.51, so the octave is invented. E4, at three times the frequency of A2, comes after it.
3. The same string on the other synth is reported as A2, A3 and E4. Its partials have about the same strength, instead of falling as $1/n$.
4. E2, B2, E3 and G#3 are found. B3 and E4 are missed. All the partials of E3, B3 and E4 fall on partials of E2, so that is not the difference. E3 raises partials 2, 4, 6… of E2, which are strong, and it comes third with 0.97. B3 raises 3, 6, 9… and E4 raises 4, 8, 12…, which matter less, and part of them has already been cancelled with B2 and E3. When their turn comes they have 0.69 and 0.67 left, and a fifth note needs 0.71.

</details>

The next figure shows three rounds of that E major. Above are the peaks, with the cancelled part in orange, and below the salience of every candidate. Follow the tallest point of the lower row from left to right.

![Three columns, one per round, for an open E major. Each has the remaining peaks on top and the salience of the candidates below. The rounds find E2, B2 and E3, and the peaks shrink from left to right.](../../figures/11-harmonic-series-and-octave-ambiguity/harmonic-summation-steps.png)

The next one puts the additive A2 beside that of case 3, at the second round, where the octave is judged.

![Second round for a single A2 on two synths. On the left the peaks fall steadily and the salience of A3 is rejected. On the right the peaks are uneven and stay strong, and A3 is accepted.](../../figures/11-harmonic-series-and-octave-ambiguity/octave-error.png)

### Play with the example

A marimo notebook has the example by hand with sliders for the second string, its height and $\gamma$, and plays the result:

```bash
uv run marimo edit docs/learn/11-harmonic-series-and-octave-ambiguity/notebooks/two_strings.py
```

Set the second string to A3 and look for a pair of settings that finds both notes. Then make the second height 0 and see what your $\gamma$ says about a single string.

## Side trip: two notes that your ear takes for one

If the partials of the octave hide among those of the lower note, the ear should have trouble too. It does, and this has been measured.

In 2020 McPherson and her colleagues played two notes at once and asked a simple question: do you hear one sound or two? They asked people in Boston and Tsimane', people of the Bolivian Amazon with little exposure to Western music, in whose tradition playing or singing in groups is unusual. Both groups said "one" by mistake more often for the octave than for any other pair, and more often for the fifth, 3:2, and the fourth, 4:3, than for pairs of about the same width without a simple ratio. This is called **fusion**. A follow-up over the internet with 100 listeners had its peaks at the same three places.

So fusion follows the same order as our two tables: the share of partials that coincide, $1/q$, and the confusion of the ideal string, $1/(pq)$. For the octave, the fifth and the fourth, those are 1, 1/2, 1/3 and 1/2, 1/6, 1/12. When musicians say that octaves and fifths *blend*, this is a large part of what they describe. It is also a use for the ambiguity: a twelve-string guitar pairs its low strings with strings an octave higher, and you hear a brighter string, not two melodies.

**It is tempting to conclude that these pairs please us because they fuse. The same study says no.** The Boston listeners fused the octave most but didn't rate it the most pleasant. The Tsimane' fused the same pairs and showed no preference for them. Blending seems to come from how ears take sounds apart, and pleasantness needs something more, part of it learned.

How solid is this? It is one careful study, with two groups, synthetic and sung notes and control tasks, and with synthetic notes the octave fused most in both groups. With sung notes the octave fused more than its neighbours in both groups, and the Tsimane' fused sung and synthetic notes alike, with the octave strongest for both kinds of notes. The Boston listeners fused sung notes less, and the Tsimane' fused more in general. It also agrees with your own experiment only on average. One person with four files can get anything.

Your ears had two ways out that our method lacks. Notes that start together belong together, and so do partials that are in tune with each other.

## Side trip: the note that nobody plays

In the example by hand, A1 got a salience of 21 with nothing at 55 Hz. That is not a flaw. [Chapter 01](https://github.com/urielsv/ChordP/issues/60) has a side trip on the missing fundamental: the ear hears the pitch of a ladder even when its lowest step is absent. A power chord, two notes with a fifth between them, is steps 2 and 3 of a ladder that starts an octave lower.

What does harmonic summation find under a full chord? Take a major chord in its simplest form, three sines with frequencies in the ratio 4:5:6, such as A3, C#4 and E4. Musicians name this chord after its lowest note, A, and call that note its **root**. Now move the A an octave up: C#4, E4, A4, in the ratio 5:6:8. The lowest note is another one, but every guitarist still calls it A major. These reorderings are **inversions**, and what they have in common is hard to say by looking at the lowest note.

Let us ask the method for the best candidate that is *not* one of the three notes, with weights $1/n$ again. For 5:6:8 the candidate at 2 has the third harmonic at 6 and the fourth at 8, so it scores $1/3 + 1/4 = 0.58$. No other unplayed candidate does better. And 2 is two octaves below 8, the A. Here are the three orders of a major chord, and of a minor one, 10:12:15:

| Chord | Lowest note | Best unplayed candidate | It is |
|---|---|---|---|
| major, 4:5:6 | root | 2 | the root, one octave down |
| major, 5:6:8 | third | 2 | the root, two octaves down |
| major, 3:4:5 | fifth | 1 | the root, two octaves down |
| minor, 10:12:15 | root | 5 | the root, one octave down |
| minor, 12:15:20 | third | 5 | the root, two octaves down |
| minor, 15:20:24 | fifth | 5 | the root, two octaves down |

(In the second column, the *third* and the *fifth* are the names of the other two notes of the chord. [Chapters 12 and 13](https://github.com/urielsv/ChordP/issues/72) explain them.) Six out of six. A sum that knows nothing about music finds the note that gives the chord its name. The function is `implied_note` in [`examples/scores.py`](examples/scores.py), and the sounds `chord-root-lowest`, `chord-third-lowest` and `chord-fifth-lowest` play a chord, and then the note that the sum finds.

Jean-Philippe Rameau wrote in 1722 that each chord has a *fundamental bass*, which need not be played. Ernst Terhardt explains it with the pitch of incomplete ladders, which he called **virtual pitch**: the ear does with a chord what it does with a single tone that lost its low partials.

Do people really *hear* the root? The evidence is thinner than the theory. Terhardt tells of a demonstration, chords in random inversions whose roots spell the melody of a French song, in which 80 to 90 % of his audiences recognized the melody. In his formal test of 1976/77, nine music students had to write down the five roots of short sequences. Three got 70 to 83 % of the sequences right, four got 8 to 20 %, and two were barely better than chance. So the root is something that some listeners can bring out, and not a sound that everybody hears.

Organ builders have bet on it for centuries. A pipe that sounds at 16 Hz is about ten meters long, so some organs offer a *resultant*: two shorter pipes, tuned as steps 2 and 3 of the missing one. Whether it works is still argued over. Colin Pykett, who writes on the physics of organs, argues that the illusion holds for the lowest few notes only, and that higher up you just hear two pipes.

For our project the lesson is a warning. A detector that is allowed to look below the lowest string *will* find notes there, and with good scores. Ours never looks under 78 Hz, almost a semitone below the low E.

## Side trip: sums, products, and counting backwards

Adding is one way to read a ladder. In 1968 Manfred Schroeder published several ways to find the pitch of a signal whose fundamental is missing. Two of them can be done by hand.

**Count the divisors.** Suppose that the peaks are 220, 330 and 440 Hz. Each could be harmonic 1, 2, 3 or 4 of something, so divide each by 1, 2, 3 and 4:

| Peak | ÷1 | ÷2 | ÷3 | ÷4 |
|---|---|---|---|---|
| 220 | 220 | **110** | 73.3 | 55 |
| 330 | 330 | 165 | **110** | 82.5 |
| 440 | 440 | 220 | 146.7 | **110** |

Only 110 is in all three rows. This is the greatest common divisor, found by voting, and it survives a few false peaks. It is also harmonic summation read from the other side. We walk up from the candidate and collect peaks; here each peak walks down and votes for candidates.

**Multiply.** Replace the sum by a product. For the lonely A2 of the example, with peaks 24, 12, 8 and 6, the product over four harmonics is $24\cdot12\cdot8\cdot6 = 13\,824$ for A2, and exactly 0 for both octaves, because each finds an empty step. The ambiguity seems to be gone.

The price is that a product believes every zero. Pluck a string at its middle and the partials with a still point there, the even ones, are not excited. The product for the *right* note is then 0 as well, while the sum still gives it $24 + 8/3 = 26.67$. With several notes there is also the opposite problem: the gaps of one ladder are filled by the others.

A sum with weights asks "how much of this ladder is there?", and a product asks "is any of it missing?". Since $\log(ab) = \log a + \log b$, a product is a sum of logarithms, and between the two there is a whole range: raise the heights to a power below 1 before adding, and a missing step hurts more, a very strong one helps less. The project uses the square root.

**Compare with a delayed copy.** Another way, which is not one of Schroeder's two, needs no spectrum. You met it in [chapter 09](https://github.com/urielsv/ChordP/issues/52), looking for the tempo. Shift the wave by one period of the candidate, multiply it by the original and average. If the wave repeats with that period, the average is as high as without the shift. This is the **autocorrelation**. A sine of amplitude $a$ and frequency $f$ contributes $\frac{a^2}{2}\cos(2\pi f/f_0)$ to it, so it is a sum over partials as well, with a cosine for a weight. For the lonely A2 it gives 410 at 110 Hz and −230 at 220 Hz, where the odd partials count negatively: the octave above is rejected. But at 55 Hz it gives 410 again, because a wave that repeats every 9 ms also repeats every 18 ms.

So each method pushes the octave problem somewhere else, and none removes it.

## Exercises

**1.** Four peaks per string, as in the example. The spectrum has peaks at 330 (24), 440 (18), 660 (12), 880 (9), 990 (8), 1320 (12) and 1760 Hz (4.5). Find the notes by hand among the candidates 110, 220, 330, 440 and 660 Hz, with $\gamma = 0.67$.

<details markdown="1">
<summary>Solution to exercise 1</summary>

| Candidate | 110 | 220 | 330 | 440 | 660 |
|---|---|---|---|---|---|
| Round 1 | 12.5 | 15.25 | **35.67** | 27.62 | 18.0 |
| Round 2 | 4.5 | 13.25 | 7.03 | **26.62** | 10.5 |

The first note is 330 Hz: $24 + 12/2 + 8/3 + 12/4 = 35.67$. Cancelling leaves 0, 6, 5.33 and 9 at 330, 660, 990 and 1320 Hz. Then 440 Hz wins with $18 + 9/2 + 9/3 + 4.5/4 = 26.62$. The scores are 35.67 and $62.29/2^{0.67} = 39.15$, so it is accepted. In round 3 the best is 660 Hz with 9.0, and $S(3) = 34.15$ is lower. The notes are E4 and A4, with heights 24 and 18. Their ratio is 4:3, and the shared peak, at 1320 Hz, is partial 4 of one and 3 of the other: $6 + 6 = 12$.

</details>

**2.** The open E major has, over its low E2, notes at the ratios 3/2, 2, 5/2, 3 and 4 (taking the small deviations of the frets as zero). What share of the partials of each falls on partials of E2? Which strings could you remove without any peak disappearing? Compare with what the debugger missed.

<details markdown="1">
<summary>Solution to exercise 2</summary>

One in $q$: 1/2 for B2, all for E3, 1/2 for G#3 ($5/2$ also has $q=2$), all for B3 and for E4. Three of the six strings, E3, B3 and E4, could go and every peak would still be there.

The debugger found E3 and missed the other two. E3 raises the partials 2, 4, 6…, which are strong and low. B3 raises 3, 6, 9… and E4 raises 4, 8, 12…, which matter less, and E3 has already claimed part of them.

</details>

**3.** (a) A third note has to raise $S$ too. Write the condition for note $j+1$ in terms of $T_j = s_1+\dots+s_j$, and evaluate it for $j = 1$ to 5 with $\gamma = 0.67$. (b) Show that with $\gamma = 1$ nothing is accepted after the first note, as long as each salience is no larger than the one before.

<details markdown="1">
<summary>Solution to exercise 3</summary>

(a) $\dfrac{T_j + s_{j+1}}{(j+1)^\gamma} > \dfrac{T_j}{j^\gamma}$ gives $\dfrac{s_{j+1}}{T_j} > \left(\dfrac{j+1}{j}\right)^{\gamma} - 1$, which is 0.591, 0.312, 0.213, 0.161 and 0.130. Compared with the *average* of the notes so far, multiply by $j$: 0.59, 0.62, 0.64, 0.64, 0.65. Every note needs about 60 % of the average before it. That suits a chord whose strings are about equally loud, and it is why a soft string gets lost.

(b) With $\gamma = 1$ the condition is $s_{j+1} > T_j/j$: the new note must beat the average of the earlier ones. If saliences never grow, it can't.

</details>

**4.** Partial $n$ of a stiff string is at $n f_0\sqrt{1 + Bn^2}$. With a tolerance of 35 cents measured from $n f_0$, up to which partial does a string with $B = 10^{-4}$ count? And with $B = 3\cdot10^{-4}$? Why not raise the tolerance to 80 cents?

<details markdown="1">
<summary>Solution to exercise 4</summary>

The deviation in cents is $1200\log_2\sqrt{1+Bn^2} = 600\log_2(1+Bn^2)$. For $B = 10^{-4}$ it is 33.9 at $n = 20$ and 37.4 at $n = 21$, so partial 20. For $B = 3\cdot 10^{-4}$, partial 11. The method can stretch this a little by choosing a candidate slightly above $f_0$, which shares the error between the low partials and the high ones.

With 80 cents, a candidate accepts partials that belong to the note one fret away, 100 cents, if that note is only 20 cents out of tune. And above partial 11 the steps are 150 cents apart or less, so every peak is within 80 cents of some multiple. Any candidate would collect them.

</details>

**5.** (Python.) Two strings, A2 with height 24 and A3 with height $h$, scored with `find_notes` and the six candidates of the example. (`string(f0, height)` in the same file makes the peaks of one string, and `together` adds two of them.) Predict first what the answer is for a very small and a very large $h$. Then try $h = 0$ to 60. For which $h$ are both notes found?

<details markdown="1">
<summary>Solution to exercise 5</summary>

```python
from two_notes import find_notes, string, together  # run it from the examples folder

candidates = [55, 110, 165, 220, 330, 440]
for h in range(61):
    print(h, find_notes(together(string(110, 24), string(220, h)), candidates))
```

For none. Up to $h = 24$ the answer is A2, and from 25 on it is A3 alone. When A3 is weaker, it doesn't bring enough to be accepted. When it is stronger, it wins the first round, and then what is left of A2 is too little: at $h = 25$, 29.0 against the 50.6 of A3, a ratio of 0.573. You can make both appear by lowering $\gamma$, as in the notebook.

</details>

**6.** (Python.) The cancellation of the example wastes something it knows. A string should have partial $n$ at $1/n$ of the first, so from the peak at $f_0$ we can predict all the others. Write a `cancel` that subtracts the prediction, never going below 0. What does a single A2 leave now? For which $h$ up to 24 are both notes of exercise 5 found? What would go wrong on a real guitar?

<details markdown="1">
<summary>Solution to exercise 6</summary>

```python
def cancel(peaks, f0, harmonics=4):
    left = dict(peaks)
    for n in range(1, harmonics + 1):
        if n * f0 in left:
            left[n * f0] -= min(left[n * f0], peaks[f0] / n)
    return left
```

A single A2 leaves nothing, so nothing is left to look like an octave. With both strings, all of A3 stays, and from $h = 20$ to 24 its salience is more than 0.591 of the first and both are found.

It works because we told it how the strings of this toy guitar are. On a real one, the strength of the partials depends on where you pluck, on the string and on its age. A wrong prediction leaves a remainder at some partials and removes too much at others. A more modest assumption is that neighbouring partials have *similar* strengths, whatever they are. A string that was played an octave higher raises the even partials and leaves the odd ones alone, and that zigzag gives it away. The project uses this idea for the partials above the 20th.

</details>

**7.** A string plucked exactly at its middle has no even partials, because each of them has a still point there. Use this to find two different performances, on strings whose other partials fall as $1/n$, that give exactly the same peaks. What would you need to know, besides this spectrum, to tell them apart?

<details markdown="1">
<summary>Solution to exercise 7</summary>

- One string: A2 with height 24, plucked near the bridge, with all its partials: 24, 12, 8, 6, 4.8, 4…
- Two strings: A2 with height 24, plucked at its middle, with peaks 24, 8, 4.8… at 110, 330, 550 Hz, and A3 with height 12, whose partials 12, 6, 4… land at 220, 440, 660 Hz.

A2 is missing exactly what A3 brings. The two lists of peaks are identical, so any method that sees only them gives the same answer to both, and is wrong about one.

What can tell them apart is something that differs between two strings and not within one: the moment each starts, how fast each fades, a small mistuning or a different stiffness, which moves the partials of the pair apart. All of it lives in *time* or in *cents*. Knowing the guitar helps too. If the A string is being held at a fret where the other note is out of reach, one of the two explanations is not playable.

</details>

## In this project

The note stage is in [`src/chordp/pitch/notes.py`](https://github.com/urielsv/ChordP/blob/main/src/chordp/pitch/notes.py), after Klapuri (2006), and the peaks in [`src/chordp/pitch/peaks.py`](https://github.com/urielsv/ChordP/blob/main/src/chordp/pitch/peaks.py). librosa has no equivalent for several notes at once, so there is no A/B test. The [bench](../00-how-to-use-this-repo/bench.md) scores the stage against synthetic chords whose notes are known.

Two things are worth taking from this section. The stop exponent decides which strings of a chord are lost and which octaves are invented. And our two synths fail in opposite ways: the additive one hides strings, and Karplus-Strong, plucked with noise, invents octaves.

### What it adds to the example

| | Example by hand | The project | Why |
|---|---|---|---|
| Input | exact peaks | peaks of an STFT with 8192 samples (372 ms), frames joined by their mean power, up to 50 dB below the tallest | The partials of the low strings need bins 2.7 Hz apart |
| Candidates | six | 78 to 1360 Hz, 10 cents apart | The range of a guitar, with room for a flat low E |
| Heights | as they are | square root | A weak string next to a strong one still counts |
| Weights | $1/n$ | $g = \dfrac{f_0 + 52}{n f_0 + 320}$, up to 20 partials and 6 kHz | Fitted by Klapuri on mixtures of real instruments, with frames of 93 ms. We use them as they are. They fall more slowly than $1/n$, the most for low notes |
| Share cancelled | $1/n$ | $0.89\,g$ | The same paper |
| Match | exact | within 35 cents, the tallest peak | Stiff and mistuned strings |
| Frequency of the note | the candidate | average of $f_n/n$ over its partials, weighted by what each one contributed | The candidates are 10 cents apart |
| Stop | $\gamma = 0.67$ | the same, and at most 6 notes | See below |
| Noise | none | the first note must have 1.6 times the median salience | See below |

For A2, $g$ is 0.377 for the first partial, 0.300 for the second and 0.064 for the 20th. So a note removes only a third of its own fundamental, and could be found twice. Candidates within 50 cents of a note already found are skipped, and that is why two strings that play the same note count as one.

The square root and the cancellation both earn their place. Without the first, the overall score F, defined below, falls from 0.911 to 0.855 on the bench (seed 0). Without the second it falls to 0.828.

**The partials above the 20th.** A note at 110 Hz is scored on its first 20 partials, up to 2200 Hz, but its octave counts partials 22, 24… 40 of the same string as its own harmonics 11 to 20. Nothing had cancelled those, and the octave of any bright string got them for free. So above the 20th we use the idea of exercise 6: each partial is expected to be as strong as the mean of its two neighbours, and only that much is removed. A played octave raises the even partials over their neighbours, and that part stays. This is a simplified form of Klapuri's *spectral smoothness* (2003). He averages over a window one octave wide, with triangular weights, and does it for every partial. We use two neighbours, and only above partial 20.

**Peaks instead of bins.** Klapuri's paper takes the largest *bin* near each multiple. With refined peaks the same stage also accepts a spectrum with logarithmic bins, such as the one of [chapter 08](https://github.com/urielsv/ChordP/issues/51). With 36 bins per octave it scores lower, 84 % recall on additive and 76 / 74 % recall and precision on Karplus-Strong. The reason is not the spacing, since 72 bins change the precision little. The windows of the high partials are short, and we averaged only five moments of each strum.

**Noise.** Noise has peaks everywhere, and harmonic summation finds a best candidate in anything. But in noise all candidates score about the same. In 60 random draws each, white and pink noise of 0.1 s or longer (pink is weaker towards high frequencies) and single clicks never had a best candidate over 1.57 times the median one. On the development chords it was always over 1.85. We ask for 1.6. Four limits:

- Noise whose power is concentrated in the lowest frequencies, such as brown noise, passes. A few strong low peaks do look like a note.
- Noise shorter than 0.1 s can pass, because it has few peaks: 36 of 60 draws of 50 ms gave notes.
- If more than half of the candidates have no salience at all, the median is 0 and anything passes. That is right for a single sine, but nothing was tested.
- With white noise ten times stronger than the strum (in power), most strums are rejected too.

### What the stop exponent costs

Klapuri found 0.70 by trial. We cancel more than he does, so notes have less left to show, and we use 0.67. Here is that difference of 0.03 on the bench, seeds 0 to 4 together. *Recall* is the share of the played notes that were found, *precision* the share of the reported notes that were played, and with $R$ and $P$ for the two, $F = 2RP/(R+P)$.

| | $\gamma = 0.67$, ours | $\gamma = 0.70$ |
|---|---|---|
| Additive, recall / precision | 87.6 / 100 % | 81.9 / 100 % |
| Additive, chords of 6 notes, recall | 81.5 % | 69.3 % |
| Karplus-Strong, recall / precision | 89.9 / 87.0 % | 87.4 / 91.5 % |
| Karplus-Strong, one string, precision | 53.3 % | 60.6 % |
| $F$, both synths | 0.908 | 0.897 |

Look at the open E major and E minor, 20 strums on the additive synth. At 0.67 the B3 is missed in 11 of them and the E4 in 6. At 0.70 they are missed in 20 and 19. The two top strings of the first chord that everybody learns are gone.

And this is what 0.70 would buy. Draw single strings, with no chord at all, and count how many are reported as two notes or more:

| Drawn strings | $\gamma = 0.67$ | $\gamma = 0.70$ |
|---|---|---|
| partials that fall exactly as $1/n$ | 0 of 144 | 0 of 144 |
| partials that fall as $n^{-0.7}$ to $n^{-1.3}$ | 18 of 96 | 0 of 96 |
| $1/n$, each partial changed at random by about 30 % | 45 of 144 | 14 of 144 |

The ideal strings need at least 0.663 to stay one note. Ours is only 0.007 above that, and strings that are a little less ideal cross the line.

We first chose 0.67 as the lowest value that keeps the ideal strings whole (at 0.66, ten of them split). We keep it, in spite of the second table, because of chords. On movable chord shapes made for development, with seeds that are in none of these tables, 0.70 lowers the additive $F$ from 0.938 to 0.907 and the recall of 6-note chords from 84.4 to 77.8 %. We saw the bench table above for both values, and it was not used to choose. Synthetic strings can't settle this. The value has to be measured again on recordings of a real guitar.

### What it misses and what it invents

- **Additive:** every chord of up to four notes on the bench is found whole. In chords of five and six notes, 85 and 82 % of the notes are found, and nothing is invented. In 83 of the 84 misses, every partial that we would score of the lost note lies within 35 cents of a partial of a lower string. The other one is a detuned B3, with a single partial that is 35.9 cents away.
- **One string, Karplus-Strong:** always found, with about nine invented notes for every ten strings. Two in three of those are octaves.

The invented octaves come from the synth more than from the method. A pluck of white noise gives all partials the same strength on average, and each one a random factor. A drawn string with 20 equal partials and *no* randomness is already reported with an octave, and one with $1/n$ is not. Randomness adds to it. The drawn strings of the table above varied by about 30 %. White noise makes each partial vary by about 50 %, and with that much, 74 of 200 strings with $1/n$ on average, all at 110 Hz, split. A real pluck excites high partials less than low ones, so real strings should fall between the two synths. We will know with recordings, in a later phase.

On random voicings, five new seeds, additive scores 98 / 99 % and Karplus-Strong 93 / 75 %.

### Tolerances and commands

The tests check that a peak is within 1.5 cents of a sine between 80 and 1400 Hz (we measured 0.93), and that additive chords keep a recall over 86 % and a precision over 97 % ([`tests/test_notes.py`](https://github.com/urielsv/ChordP/blob/main/tests/test_notes.py), [`tests/test_peaks.py`](https://github.com/urielsv/ChordP/blob/main/tests/test_peaks.py)). The parabola is that good because of the Hann window. Without a window the same test gives 9 cents. Two equal sines 3 bins apart are found as two; closer than 2 bins they are one peak in the wrong place.

```bash
uv run python -m debugger.export partial-ladders --seed 0
uv run python -m debugger.export two-notes-by-hand --seed 0
uv run python -m debugger.export peak-interpolation --seed 0
uv run python -m debugger.export harmonic-summation-steps --seed 0
uv run python -m debugger.export octave-error --seed 0
uv run python -m bench bench.estimators:harmonic_summation_stft --seed 0 --by-size
uv run pytest docs/learn/11-harmonic-series-and-octave-ambiguity
```

## What goes wrong

- **Taking the lowest strong peak, or the tallest, for the note.** The fundamental can be weak or absent, and the tallest peak is often partial 2 or 3. The answer comes out an octave or more off.
- **Equal weights for all harmonics.** The octave below ties with the true note, and the answers come out one or two octaves too low.
- **Deleting the partials of a note completely.** The next note loses all the peaks it shared. Chords with a fifth or an octave lose their upper strings.
- **Removing nothing.** The same string is found again as its octave, then at three times its frequency, until the limit of notes.
- **Tuning on single notes only, or on chords only.** Single notes ask for a high $\gamma$ and full chords for a low one. Each looks solved until you test the other.
- **A generous tolerance.** With 80 cents, high partials match any candidate and the saliences all rise together.
- **Trusting the cents of a refined peak in a chord.** Where two partials merged, the parabola is precise about a frequency that no string has.

## Summary

- The partials of a note stand on a ladder with step $f_0$. Harmonic summation scores a candidate by adding what the spectrum has at the steps of its ladder, with weights that fall so that the octave below doesn't win.
- Several notes are found one at a time: score, take the best, cancel a share of its partials, repeat, and stop when a new note doesn't raise $S(j)$.
- At the ratio $p/q$, one in $q$ partials of the upper note is shared. The octave shares all of them, so it adds no peak, only height.
- An octave can be invented or missed, and $\gamma$ trades one for the other. From one spectrum the question sometimes has no answer.
- A parabola through three log magnitudes locates a peak about thirty times better than the largest bin does, if only one sine is there.

We have names for the frequencies of a chord, but "E2, B2, E3, G#3" is not yet what a guitarist would say. [Chapter 12](https://github.com/urielsv/ChordP/issues/72) is about the distances between notes, and about how a few of them make a scale and a chord.

## Where to go next

Start here:

- *Video, 15 min.* Andrew Huang, [The most mind-blowing concept in music (Harmonic Series)](https://www.youtube.com/watch?v=Wx_kugSemfY), 2020. The ladder of partials with many sounds, some of them from a bass guitar.
- *Notebook.* Müller, FMP Notebooks, [Salience Representation](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C8/C8S2_SalienceRepresentation.html). The part "Harmonic Summation" does what we do, on a recorded melody and for one voice. Its weights are powers $\alpha^{h-1}$, not our $1/n$.

Going deeper:

- *Paper.* McPherson, Dolan, Durango, Ossandon, Valdés, Undurraga, Jacoby, Godoy and McDermott, [Perceptual fusion of musical notes by native Amazonians suggests universal representations of musical intervals](https://doi.org/10.1038/s41467-020-16448-6), Nature Communications, 2020 (free). The experiment of the first side trip. Figures 3 and 4 have the results for each pair of notes.
- *Web pages.* Ernst Terhardt, [Virtual pitch](https://terhardt.userweb.mwn.de/ter/top/virtualp.html) and [Basse fondamentale](https://terhardt.userweb.mwn.de/ter/top/basse.html). The second side trip, by the author of the theory. The tests with listeners are at the end of the second page.
- *Web page.* Colin Pykett, [Resultant Bass, Beats and Difference Tones: the facts](https://colinpykett.org.uk/resultantbass.htm), 2011. Why the two organ pipes make no low sound in the air, and what the ear may do.
- *Book, free online.* Julius O. Smith III, *Spectral Audio Signal Processing*, [Quadratic Interpolation of Spectral Peaks](https://ccrma.stanford.edu/~jos/sasp/Quadratic_Interpolation_Spectral_Peaks.html). The parabola in more detail. The next pages of the book deal with its small systematic error.

Original source:

- *Paper, 6 pages.* Klapuri, [Multiple Fundamental Frequency Estimation by Summing Harmonic Amplitudes](https://archives.ismir.net/ismir2006/paper/000125.pdf), ISMIR 2006. Our method is the "iterative estimation and cancellation" of section 2.4. It writes a candidate as a period $\tau$ and not as a frequency.
- *Paper.* Klapuri, [Multiple fundamental frequency estimation based on harmonicity and spectral smoothness](https://doi.org/10.1109/TSA.2003.815516), IEEE Transactions on Speech and Audio Processing, 2003 (paywalled; [free copy at Columbia](https://www.ee.columbia.edu/~dpwe/papers/Klap03-multif0.pdf)). Section II-C is about partials that coincide and the idea that neighbours have similar strengths. Its figure 5 shows which pairs of notes cause errors.
- *Paper.* Schroeder, [Period Histogram and Product Spectrum: New Methods for Fundamental-Frequency Measurement](https://doi.org/10.1121/1.1910902), Journal of the Acoustical Society of America, 1968 (paywalled). The divisors and the product of the third side trip. We used its abstract, which is free.
