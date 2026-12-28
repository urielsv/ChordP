# 01. Sound, pitch and decibels

Pluck the open low E string of a guitar. While it rings, touch it for an instant, lightly, right over the twelfth fret. The low note disappears and a note one octave higher goes on ringing. You didn't pluck that note. It was sounding inside the first one all along, and your finger only silenced what covered it.

So "one note" is already many sounds at once, and a program that listens to a guitar has to deal with all of them. This chapter explains where they come from. On the way it builds the two scales that the rest of the book measures with: cents for pitch and decibels for level.

## Before you start

You need Calculus 1 and 2, basic Python, and a terminal opened in the root folder of the repository. The commands of the book start with `uv run`, which runs them with the right version of Python and of every library. If you don't have it, [install uv](https://docs.astral.sh/uv/getting-started/installation/), and then run this once:

```bash
uv sync
```

A guitar helps, but nothing here depends on having one. Use headphones if you can. Laptop speakers play the lowest notes of a guitar very weakly, which is the subject of one of the side trips.

After this chapter you can:

- turn a frequency into a note name and cents, and go back;
- turn a ratio of pressures or of energies into decibels, and find the level of several sounds together;
- choose steps of pitch or of loudness that sound equal, and say why that calls for a logarithm;
- find the frequencies at which a string can vibrate, and which of them survive a finger over fret 12, 7 or 5;
- make a note out of numbers and listen to it.

## The idea

### What travels is a squeeze

A string moves the air next to it, that air pushes the air a little farther away, and the push travels. The air itself doesn't. It moves back and forth around the place where it started, while the squeeze goes from the guitar to your ear at about 343 m/s.

The figure shows the air at one instant, as dots, with two curves under it. Look at the places where the dots are most crowded, and see what the orange curve does there.

![Top: dots that stand for the air, crowded in two narrow bands and thin between them. Bottom: the pressure, highest at the crowded bands, and how far the air has moved, which is zero at those same places.](../../figures/01-sound-pitch-and-decibels/pressure-wave.png)

The pressure is highest where the air has *not* moved. The air on the left of that place has moved right, the air on the right has moved left, and the middle is squeezed between them. The displacement in the picture is exaggerated about a million times. In a real sound it is tiny, and the pressure changes little too: a loud sound changes it by about 1 pascal (Pa), one part in a hundred thousand of the pressure of the atmosphere.

An ear and a microphone both respond to pressure at one place, so in this book a sound is a function of time: the **pressure** above or below its resting value, instant by instant. When it repeats, it has a **period** (the time of one repetition, 9.1 ms for the open A string), a **frequency** (repetitions per second, 110 hertz or Hz) and an **amplitude**, which is how far the pressure goes from its resting value.

### The ear compares

The low E string of a guitar sounds at 82.4 Hz, and the F at its first fret at 87.3 Hz. That is a step of 4.9 Hz. The same step on the high E string, from fret 12 (E) to fret 13 (F), is 39.2 Hz, eight times more. You hear the same distance both times, because what is equal is the *ratio*: both F's are 1.059 times their E.

The next figure places the frets 0 to 12 of the two E strings, first on an axis of hertz and then on an axis where equal distances are equal ratios. Compare the spacing of the frets.

![Two charts of the notes of the low and the high E strings. On an even axis in hertz the low notes are crowded together and the high ones spread apart. On an axis where each mark doubles the frequency, both strings have the same even spacing.](../../figures/01-sound-pitch-and-decibels/guitar-frequencies.png)

On the second axis both strings have the same frets. That axis is the one your ear uses for **pitch**, the sensation of a sound as high or low, and it is why music is written in note names and not in hertz.

Loudness works in a similar way. If you add the same amount of pressure to a quiet sound and to a loud one, the quiet one changes a lot and the loud one hardly at all. Steps feel closer to equal when each one multiplies the pressure by the same number.

A scale that turns multiplying into adding is a logarithm. Hence cents for pitch and decibels for level: both are logarithms of a ratio.

### Why one string plays many notes

A string is held at both ends. It can swing as a single arc, but it can also swing in two halves, with a point in the middle that stays still, or in three thirds, or in four quarters. Each shape has its own frequency: the halves swing twice as fast as the single arc, and the thirds three times as fast.

The figure shows the first four shapes for the low E. The dashed lines are the places right over frets 5, 7 and 12. Look for the shapes that have a still point on each line.

![Four shapes of a vibrating string between nut and bridge, with 1, 2, 3 and 4 arcs, at 82.4, 164.8, 247.2 and 329.6 Hz. The middle of the string, over fret 12, is a still point of shapes 2 and 4. Fret 7 is over a still point of shape 3, and fret 5 over one of shape 4.](../../figures/01-sound-pitch-and-decibels/string-modes.png)

A plucked string does all of these at the same time, and the sound you hear is their sum. Now the experiment of the first paragraph has an explanation. A finger over fret 12 stops every shape that moves there, which are those with 1, 3, 5… arcs. The shapes with 2, 4, 6… arcs have a still point under the finger and don't notice it. The slowest of them is twice as fast as the open string: one octave up.

## An example by hand

What notes are inside the low E? Its frequency is 82.41 Hz, and the others are 2, 3, 4… times that.

To name them we need the names. An **octave** is a ratio of 2, and two notes one octave apart share the same letter. The octave is divided in 12 equal steps called **semitones**, and one fret is one semitone. Equal steps means equal ratios, so a semitone is the ratio that gives 2 when you multiply by it 12 times:

$$2^{1/12} \approx 1.0595.$$

Going up one semitone at a time, the names are C, C#, D, D#, E, F, F#, G, G#, A, A#, B, and then C again. The sharp sign, #, means "one semitone higher". A number after the name says which octave, and it changes at each C: the note after B3 is C4. The open strings of a guitar are E2, A2, D3, G3, B3 and E4. By agreement, A4 is 440 Hz, and everything else follows from it.

Now count semitones up from E2. The number of semitones in a ratio $r$ is the power of $2^{1/12}$ that gives $r$, which is $12\log_2 r$:

| Ratio | Frequency (Hz) | Semitones above E2 | Nearest note |
|---|---|---|---|
| 1 | 82.4 | 0 | E2 |
| 2 | 164.8 | 12 | E3 |
| 3 | 247.2 | 19.02 | B3 |
| 4 | 329.6 | 24 | E4 |
| 5 | 412.0 | 27.86 | G#4 |
| 6 | 494.4 | 31.02 | B4 |
| 7 | 576.8 | 33.69 | D5 |

The low E contains E in three octaves, and also two B's, a G# and something close to a D. Those are the four notes of an E7 chord, from a single string. It is also the main difficulty of this project: when a chord sounds, a B may be there because someone played it, or because it is inside an E. [Chapter 11](https://github.com/urielsv/ChordP/issues/54), still to be written, is about telling the two apart.

The table shows something else. Except for the octaves, no number of semitones is whole. The one with ratio 5 is 0.14 of a semitone below the G# of the frets. The notes that a string contains and the notes that the frets play are almost the same, and not quite. One of the side trips follows that thread.

## The math

### Cents

For small differences the semitone is too big, so it is divided in 100 **cents**. The distance in cents from a frequency $f_1$ to a frequency $f_2$ is

$$1200\,\log_2\frac{f_2}{f_1}.$$

An octave is 1200 cents. A guitar tuned to A4 = 442 Hz, not 440, is 7.9 cents sharp, in all its notes at once. An error of 2 Hz would be a different thing for each string: 41.5 cents at the low E, almost half a fret, and 5.2 cents at E5, the twelfth fret of the high E. This is the reason to give the tuning of a guitar in cents and never in hertz.

To name a frequency, measure from A4: compute $12\log_2(f/440)$, round it to the nearest whole number to find the note, and turn what is left over into cents. For example, 412.0 Hz is 1.14 semitones below A4. The nearest note is G#4, one semitone below, and the 0.14 left over means 14 cents flat.

### How much energy a sound carries

Decibels compare energies, so we need the energy of a sound wave. The answer is short: it goes with the square of the pressure. Two steps of calculus show why, and the first one is the picture of the squeezed air.

Let $s(x,t)$ be how far the air at position $x$ has moved at time $t$. Take a wave that goes to the right at the speed of sound, $c$:

$$s(x,t) = S\cos\!\big(2\pi f\,(t - x/c)\big).$$

The minus sign makes it travel: the air at $x$ does now what the air at 0 did $x/c$ seconds ago.

**From displacement to pressure.** If two neighbouring points move by the same amount, the air between them is not squeezed. What squeezes it is a *difference* in displacement, so the pressure $p$ depends on the derivative along $x$:

$$p = -K\,\frac{\partial s}{\partial x}.$$

The symbol $\partial$ marks an ordinary derivative of a function that has two variables: here along $x$, with $t$ held fixed, as in a photograph of the wave.

The minus sign is the figure: where the displacement falls from left to right, neighbours come together and the pressure rises. The constant $K$ says how hard the air is to squeeze. It is related to the speed of sound, $K = \rho c^2$, where $\rho$ is the density of the air, 1.2 kg/m³. (We take that relation from physics. It says that sound is faster in a medium that is stiffer or lighter.)

**From pressure to power.** The wave depends only on $t - x/c$, so its derivative along $x$ is its derivative in time divided by $-c$. The derivative in time is the velocity of the air, $v$. Put that in the formula above:

$$p = \rho c\, v.$$

Pressure and velocity rise and fall together. Now, pressure is a force per square metre, and a force times a velocity is a power, the energy delivered per second. So $p\,v$ is the power that crosses each square metre. With $v = p/(\rho c)$, its average over time is the **intensity** of the sound:

$$I = \frac{\text{average of } p^2}{\rho c}.$$

The part to remember is the square. **Twice the pressure is four times the energy.**

The square root of the average of $p^2$ has a name, the **RMS** (root mean square) of the sound, and it is the usual way to give the strength of a sound with one number. The average of $\cos^2$ over whole periods is ½, so a wave of amplitude $A$ has an RMS of $A/\sqrt2$.

### Decibels

The quietest sound that a healthy ear hears at 1000 Hz has an RMS pressure of about 20 millionths of a pascal. Sounds that hurt have about a million times more pressure. In energy the range is a million squared, $10^{12}$. The **decibel** (dB) makes these numbers manageable. The **level** of a sound of intensity $I$, compared with another one of intensity $I_0$, is

$$10\,\log_{10}\frac{I}{I_0} = 20\,\log_{10}\frac{p_\text{rms}}{p_0}\ \text{ dB},$$

where $p_\text{rms}$ and $p_0$ are the RMS pressures of the two sounds.

There are not two kinds of decibel. The intensity goes with the square of the RMS pressure, and a square comes out of a logarithm as a factor of 2. Use 10 for energies and 20 for pressures, amplitudes and samples.

A few values are worth knowing by heart, because you will read them in every plot of this book:

| Amplitude × | Energy × | Decibels |
|---|---|---|
| 2 | 4 | +6 |
| 1.41 | 2 | +3 |
| 10 | 100 | +20 |
| 0.5 | 0.25 | −6 |
| 0.001 | 0.000 001 | −60 |

A decibel is a ratio, so a level means nothing until you say what it is compared with. For sound in air the reference is that quietest sound, $p_0 = 20$ µPa, and the result is often written *dB SPL* (sound pressure level). A conversation is around 60 dB: a thousand times that pressure. For samples in a computer the reference is often the largest value in the recording. Then the loudest point is 0 dB and all the rest is negative, as in the plots of [chapter 06](../06-time-frequency-uncertainty/README.md).

**Adding sounds is not adding decibels.** Two guitars at 60 dB each make 63 dB together and not 120. To see why, take their pressures at one instant, $p_1$ and $p_2$. The pressure at your ear is the sum, and its square is

$$(p_1 + p_2)^2 = p_1^2 + p_2^2 + 2p_1p_2.$$

If the two sounds have nothing to do with each other, the product $p_1p_2$ is positive as often as negative, and it averages to zero. What is left is the sum of the energies: twice the energy, +3 dB. If the two are exact copies in step, then $p_1 = p_2$, the product counts in full, and the energy is four times larger: +6 dB. Remember that product $p_1p_2$ and its average. [Chapter 04](../04-dft-fft-and-phasors/README.md) takes them and makes a detector of frequencies.

**Decibels are not loudness either.** Loudness is what you feel, and it can only be measured by asking people. On average they call a sound "twice as loud" when its level rises by about [10 dB](https://www.animations.physics.unsw.edu.au/jw/dB.htm), so ten guitars sound twice as loud as one. This holds for sounds that are not very quiet, and individual answers vary. Frequency matters too. The ear is much less sensitive to low notes, so an 82 Hz tone needs a higher level than a 1000 Hz tone to sound equally loud. (The [equal-loudness curves](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C1/C1S3_Dynamics.html) show by how much.) A detector works with the levels, and it can find a note that you barely notice.

### The frequencies of a string

A bump on a string travels along it at a speed that we call $c_s$. It depends on how tight and how heavy the string is. When it reaches the bridge it bounces and comes back, so there are always waves going both ways. Take two equal ones, one to the right and one to the left:

$$\sin\!\big(2\pi f(x/c_s - t)\big) + \sin\!\big(2\pi f(x/c_s + t)\big) = 2\,\sin\!\left(\frac{2\pi f x}{c_s}\right)\cos(2\pi f t).$$

(It is the formula for $\sin(a-b)+\sin(a+b)$.) On the right side, position and time have separated. Every point of the string moves in time with the same cosine, and the first factor says how much each point moves. Nothing travels any more. This is a **standing wave**, and the points where the first factor is zero, which never move, are its **nodes**.

The formula already gives a node at $x = 0$, the nut. The bridge, at $x = L$, has to be one too:

$$\sin\!\left(\frac{2\pi f L}{c_s}\right) = 0
\quad\Longrightarrow\quad \frac{2\pi f L}{c_s} = n\pi
\quad\Longrightarrow\quad f_n = n\,\frac{c_s}{2L}, \qquad n = 1, 2, 3, \dots$$

This is where the whole numbers come from: only a whole number of arcs fits between two fixed ends. Each of these waves is a **partial** of the note. The first one, $f_1$, is the **fundamental**, usually written $f_0$, and it gives the note its name. When the partials are exact multiples of the fundamental, as here, they are also called **harmonics**.

On a guitar, $L$ is about 0.648 m, so the low E gives $c_s = 2Lf_1 = 106.8$ m/s. That is three times slower than sound in air, and it has a consequence: the wave that the string sends into the air, $343/82.4 = 4.2$ m long, is much longer than the string itself.

Two more facts about the guitar come out of the same formula:

- **Frets.** Pressing a string shortens $L$ and changes nothing else, so the frequency goes as $1/L$. To go up $k$ semitones the string must be $2^{-k/12}$ of its length. Fret 12 is at the half. Fret 7 is at 0.3326 of the way from the nut, very close to one third, and fret 5 at 0.2508, very close to one quarter. That is why a light touch over those frets isolates partials 3 and 4.
- **The same note with another colour.** The partials say which note it is by their spacing, and their amplitudes give the sound its character, its **timbre**. Pluck near the bridge and then over the soundhole: the frequencies are the same, and the amplitudes are not.

A real string is slightly stiff, so its partials are a little higher than exact multiples. [Chapter 07](../07-string-physics-and-karplus-strong/README.md) deals with that and with what makes the partials fade.

## The code

The functions of this section are in [`examples/notes_and_levels.py`](examples/notes_and_levels.py). First, the name of a frequency, with the method of the math section. The 57 is the number of semitones from C0, where the numbering of the octaves starts, up to A4:

```python
def note_and_cents(f):
    semitones = 12 * np.log2(f / 440)  # above A4
    nearest = round(semitones)
    octave, step = divmod(nearest + 57, 12)
    return f"{NAMES[step]}{octave}", 100 * float(semitones - nearest)
```

`divmod` gives the quotient and the remainder of a division: whole octaves, and the position inside the octave.

Then the levels. To add sounds that are unrelated, go back to energies, add, and return to decibels:

```python
def level_db(p, p_reference):
    return 20 * float(np.log10(p / p_reference))


def add_levels(levels):
    intensities = 10 ** (np.array(levels) / 10)
    return 10 * float(np.log10(np.sum(intensities)))
```

Finally, a sound. A loudspeaker needs to be told where to be, many times per second. The numbers that say so are called **samples**, and 44 100 per second is the usual amount. ([Chapter 03](../03-sampling-and-aliasing/README.md) explains why so many, and what goes wrong with fewer.) So we make an array `t` with the time of each sample, and compute the pressure at all those times at once. An operation on a numpy array works on each of its elements, so no loop over the time is needed:

```python
def string_note(f0, partials, seconds=2.0):
    t = np.arange(round(SR * seconds)) / SR
    y = np.zeros(len(t))
    for n in partials:
        y += np.sin(2 * np.pi * n * f0 * t) / n
    fade = np.minimum(1, (t[-1] - t) / 0.05)
    return y * np.exp(-2 * t) * fade
```

`NAMES` is the list of the twelve names from C to B, and `SR` is 44 100. The amplitudes $1/n$ and the decay $e^{-2t}$ are not measured from a guitar. They are a simple choice that sounds plucked. The `fade` brings the last 0.05 s down to zero, because a sound that is cut off ends with a click. The project has a function that writes samples between −1 and 1 to a sound file, so three lines are enough to hear a note:

```python
import numpy as np

from chordp.synth.wav import write_wav

y = string_note(82.41, [1, 2, 3, 4, 5, 6])
write_wav("low-e.wav", 0.8 * y / np.max(np.abs(y)), sr=SR)
```

## Try it

### Hear the two scales

This command writes seven short files to a folder called `sounds`, and you can open them with any player. Start with the volume low.

```bash
uv run python docs/learn/01-sound-pitch-and-decibels/examples/make_sounds.py
```

Play the first four. In `steps-same-hertz.wav` seven tones go from 110 to 440 Hz, adding 55 Hz each time. In `steps-same-ratio.wav` they go between the same two tones, multiplying by the same number each time. The other pair, `louder-same-pressure.wav` and `louder-same-decibels.wav`, does the same with the amplitude, in six tones from 0.1 to 0.6. Before you listen, write down in which part of the first file the steps will sound larger.

<details markdown="1">
<summary>What you should hear</summary>

In the first file the steps shrink: the first one jumps from A2 to E3, seven semitones, and the last one is not even three. In the second file each step is the same musical distance, four semitones.

With the amplitudes, equal steps of pressure sound like a large jump followed by smaller and smaller ones. Equal ratios, here steps of 3.1 dB, sound more regular.

</details>

### Touch the string

The notebook makes the low E out of partials, and you can rest a finger over a fret. It shows the partials that survive and three periods of the open string, and it has a player for the sound.

```bash
uv run marimo edit docs/learn/01-sound-pitch-and-decibels/notebooks/touch_the_string.py
```

Write down which note you expect with the finger over fret 12, over fret 7 and over fret 5, and how many times the wave will repeat inside the picture. Then try them, on the guitar too if you have one. Without a guitar or the notebook, `touch.wav` from the last script plays the open string and then the touches over frets 12, 7 and 5.

<details markdown="1">
<summary>What you should see and hear</summary>

Fret 12 leaves partials 2, 4, 6… and you hear E3. Fret 7 leaves 3, 6, 9… and you hear B3, which is not an E at all. Fret 5 leaves 4, 8, 12 and you hear E4, the open first string. The wave repeats 6, 9 and 12 times: 2, 3 and 4 times for each period of the open string.

On a real guitar the touch works only right over the metal of the fret, not behind it where you press to play. The nodes are points, and a centimetre away the string moves.

</details>

## Side trips

You can skip these three. Later chapters don't need them.

### Side trip: why 12 notes, and why a guitar is never in tune

A string contains the ratio 3:2, between its partials 3 and 2. Two notes with that ratio blend well, because many of their partials coincide, and musicians call the distance a **fifth**. (The name counts letters. [Chapters 12 and 13](https://github.com/urielsv/ChordP/issues/72), on music theory, will explain it.) Suppose you want an instrument on which every note has its fifth. Start anywhere and go up by 3/2, again and again. You get new notes, and the hope is that at some point you land on a note you already have, some octaves higher, and the set is complete.

That never happens. It would need

$$\left(\frac32\right)^m = 2^k, \qquad\text{that is,}\qquad 3^m = 2^{k+m},$$

and the left side is odd while the right side is even. But 12 steps come close: $(3/2)^{12} = 129.75$, and seven octaves are $2^7 = 128$. The gap is 23.5 cents, about a quarter of a fret. It is called the *Pythagorean comma*.

So a choice is needed, and ours is to make 12 *equal* steps and spread the gap among all of them. Seven of those steps are 700 cents, and a pure fifth is 701.96. How good is 12? The figure asks the same for every number of equal notes from 5 to 53: how far is a pure fifth from the nearest step? Look for the first short bar.

![Bars with the error in cents of the best fifth for 5 to 53 equal notes per octave. The bar of 12 is 2 cents, far below its neighbours. The next one that is clearly better is 41, with 0.5, and then 53, with 0.1.](../../figures/01-sound-pitch-and-decibels/why-twelve.png)

With 12 notes the error is 2.0 cents. No other number does better until 29, and it gains little: 1.5 cents, for more than twice the notes. To do clearly better you would need 41 notes, or 53. So 12 is a very good number, though the fifth is only one of the reasons that one could give for it.

The fifth is almost perfect, but the frets pay elsewhere. The ratio 5:4, between partials 5 and 4, is 386.3 cents, and the nearest fret is at 400. That is an error of 14 cents. You can judge it by ear: the file `chord-pure-then-frets.wav` plays a chord with the ratios 4:5:6 and then the same chord as the frets play it. The first one is still. In the second one the sound wavers, and [chapter 02](../02-complex-numbers-and-phasors/README.md) explains the wavering.

**This spoils a popular way to tune.** Many players match the fifth-fret harmonic of the low E with the seventh-fret harmonic of the A string, then go on in the same way with A and D, and D and G. The first pair is partial 4 of one string against partial 3 of the next:

$$4 \times 82.41 = 329.63\ \text{Hz}, \qquad 3 \times 110 = 330.00\ \text{Hz}.$$

On a guitar tuned to the frets these two do *not* agree. If you make them agree, the A string ends up 2 cents flat. The error accumulates from string to string, and the G ends up 5.9 cents flat. Then a chord mixes strings with an error and frets without it. The harmonics are perfectly in tune, but with the string, not with the frets.

### Side trip: the low note that your phone cannot play

A phone speaker is too small to move the air at 82 Hz, and yet you recognise the low E of a guitar on a phone. The partials from the second or third up do sound, and the note you hear is still E2, a frequency that is not in the air.

The file `missing-fundamental.wav` has the low E with 12 partials, then without the first one, then the first one alone. Listen to it with headphones, and compare the pitch of the first two. The figure compares the first two in the same way, with 8 partials and without the decay. Look at the time between two dashed lines.

![Two waves over 36 ms. The top one has partials 1 to 8 and the bottom one partials 2 to 8. They have different shapes, and both repeat every 12.1 ms.](../../figures/01-sound-pitch-and-decibels/missing-fundamental.png)

Without its fundamental the wave has another shape and the *same period*. In 12.1 ms the second partial fits 2 whole periods, the third fits 3, and so on, so the sum starts again. No shorter time works for all of them, because 2 and 3 have no common divisor. The ear seems to use that common period, or the common spacing of the partials, to assign a pitch.

This is the effect of the **missing fundamental**, and it has been discussed since the 1840s. Helmholtz, in 1863, proposed that the ear itself creates the missing tone, because its response is not perfectly proportional: such a device adds the *difference* between two frequencies that enter it, and here the difference is always $f_0$. An experiment by Schouten and others in 1962 went against that idea. They moved all the partials up by the same number of hertz. The differences did not change, but the pitch that people heard moved. (The introduction of [this paper](https://arxiv.org/abs/chao-dyn/9907002) tells the story and gives the original references.) So the pitch is worked out from the whole pattern of partials, and how exactly is still being studied.

How solid is it? The effect is easy to reproduce, and it is why a [telephone](https://www.scientificamerican.com/blog/roots-of-unity/your-telephone-is-lying-to-you-about-sounds/) carries deep voices whose fundamental it cuts. But people differ. The same article describes a study in which two sounds were chosen so that the lowest partial went up while the missing fundamental went down. Some listeners heard the pitch rise, and others heard it fall.

A power chord may use the same effect. Its two notes, say A3 (220 Hz) and E4 (330 Hz), are partials 2 and 3 of an A2 that nobody plays. The chord can suggest that lower note, which may be part of why it sounds heavier than its two notes.

For us it is a warning. "Find the lowest strong frequency" is not a method to find the note, and chapter 11 will need the whole pattern too.

### Side trip: the quietest sound, and the sound of the room

How far does the air move in the quietest sound you can hear? The math section has all we need. The velocity is the derivative of the displacement, so its amplitude is $2\pi f S$, and $p = \rho c v$ gives the amplitude of the displacement:

$$S = \frac{p}{2\pi f \rho c}.$$

At 1000 Hz, with an RMS pressure of 20 µPa, the amplitude of $p$ is $\sqrt2$ times larger and

$$S = \frac{\sqrt2 \times 20\times10^{-6}}{2\pi \times 1000 \times 1.2 \times 343} \approx 1.1\times10^{-11}\ \text{m}.$$

An atom is about $10^{-10}$ m wide. At the threshold of hearing the air moves back and forth by a tenth of an atom. A sound at 120 dB, painfully loud, has a pressure a million times larger, and still moves the air by only a hundredth of a millimetre.

The frequency is in the denominator. For the same pressure, a tone four times lower needs four times more movement. That is why bass speakers are large and why you can see them move, and why the phone of the last side trip doesn't try.

**The room.** In the open air, a small source loses 6 dB each time you double your distance from it. Indoors the level falls much less, because the walls send the sound back. A recording made from across a room is never just the guitar. This is why the project starts from a signal taken directly from the pickups, without a room.

## Exercises

**1.** A tuner without note names shows 196.9 Hz for the open G string. (a) How many cents is it off? (b) You press the fifth fret of that string. What frequency do you hear, and how many cents is it off?

<details markdown="1">
<summary>Solution to exercise 1</summary>

(a) $12\log_2(196.9/440) = -13.92$ semitones from A4. The nearest whole number is −14, which is G3, and 0.08 semitones are left: 8 cents sharp.

(b) Five semitones up is a factor $2^{5/12}$: 262.8 Hz. That is C4, again 8 cents sharp. The error in hertz grew from 0.9 to 1.2, but a fret multiplies, and multiplying doesn't change the cents. A badly tuned string is off by the same number of cents along the whole neck.

</details>

**2.** (a) The time it takes a sound to fall to a thousandth of its pressure is a standard way to describe how long it rings. How many decibels is that, and what fraction of the energy is left? (b) Two guitars play different notes, each at 56 dB. What is the level of the two? (c) And how many such guitars do you need for 66 dB?

<details markdown="1">
<summary>Solution to exercise 2</summary>

(a) $20\log_{10}(0.001) = -60$ dB. The energy goes with the square, so one millionth is left. The project calls this time T60.

(b) Twice the energy, +3 dB: 59 dB.

(c) 10 dB more is ten times the energy: ten guitars. To a listener they sound about twice as loud as one, which says a lot about being heard in a band.

</details>

**3.** (a) On the open A string (110 Hz) you rest a finger over fret 4. Fret 4 is at 0.206 of the length. Which partials survive? What note do you hear, and how far is it from the one that the frets play? (b) (Python.) Write a program that prints the names and cents of the partials up to number 12 that survive a finger over fret 7, and then over fret 5. Predict the first name of each list.

<details markdown="1">
<summary>Solution to exercise 3</summary>

(a) 0.206 is close to 1/5. A node at 1/5 belongs to the shapes with 5, 10, 15… arcs, so you hear $5\times110 = 550$ Hz. That is 3.86 semitones above A4: C#5, 14 cents flat. The same 14 cents appear in the table of the example, because partial 5 is always that far from the frets.

This harmonic is weaker and harder to play. Its node is narrow, and 0.206 is not exactly 0.2.

(b) Over fret 7 the multiples of 3 survive, and over fret 5 the multiples of 4:

```python
import numpy as np

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
for m in (3, 4):
    for n in range(m, 13, m):
        semitones = 12 * np.log2(n * 110 / 440)
        nearest = round(semitones)
        octave, step = divmod(nearest + 57, 12)
        print(n, NAMES[step] + str(octave), round(100 * (semitones - nearest)))
```

It prints E4, E5, B5 and E6 for fret 7, and A4, A5 and E6 for fret 5. All of them are 0, 2 or 4 cents from a fret. Partial 12 is in both lists, since 12 is a multiple of 3 and of 4.

</details>

**4.** You pluck a string at exactly one fifth of its length from the bridge. Think of the still points and say which partials will be missing from the sound. Where would you pluck to silence all the even partials?

<details markdown="1">
<summary>Solution to exercise 4</summary>

Pulling the string at a point can't start a shape that has a node there, because that shape needs the point to stay still. At 1/5 of the length the missing partials are 5, 10, 15…

The even partials all have a node in the middle. Pluck over fret 12 and only 1, 3, 5… sound. The result is a rounder, hollow tone, and you can hear it on any guitar. Note that it is the opposite of touching there: the finger that touches keeps exactly the partials that the pick cannot start.

</details>

**5.** Two tones, of 110 Hz and 440 Hz, have the same pressure amplitude. Compare their levels in decibels, and how far they move the air. Which one sounds louder?

<details markdown="1">
<summary>Solution to exercise 5</summary>

The intensity depends on the pressure and not on the frequency, so the levels are equal: 0 dB of difference.

The displacement is the integral of the velocity, and integrating a wave of frequency $f$ divides its amplitude by $2\pi f$. The velocity amplitudes are equal, because $v = p/(\rho c)$, so the 110 Hz tone moves the air 4 times farther.

The 440 Hz tone sounds louder, because the ear is less sensitive to low frequencies. Three questions about "how big" a sound is, with three different answers.

</details>

**6.** Play the notes A3 (220 Hz) and E4 (take it as exactly 330 Hz) together. After how much time does the sum of the two waves repeat? What note has that period?

<details markdown="1">
<summary>Solution to exercise 6</summary>

The sum repeats after a time that holds a whole number of periods of both. In 1/110 s there are 2 periods of the first and 3 of the second, and nothing shorter works. That is the period of A2, 110 Hz, an octave below the lowest note that is played.

On a real guitar E4 is 329.6 Hz, so the pattern repeats only approximately.

</details>

**7.** (Python.) Make the open A string (110 Hz) out of numbers and listen to it. Use the recipe of the code section: amplitudes $1/n$, partials up to 12, decay $e^{-2t}$, 2 seconds. (a) Write one file with the whole string and then the string plucked over fret 12, as in exercise 4. Before you play it, write down what will be the same in the two notes and what will change. (b) Write another file with the second note three times, louder each time, in steps that sound equal. The last one has a peak of 0.8. What peaks do you give the other two?

<details markdown="1">
<summary>Solution to exercise 7</summary>

Save this as `pluck.py` in the root folder of the repository and run it with `uv run python pluck.py`:

```python
import numpy as np

from chordp.synth.wav import write_wav

SR = 44100
t = np.arange(2 * SR) / SR


def pluck(partials):
    y = sum(np.sin(2 * np.pi * n * 110 * t) / n for n in partials)
    y = y * np.exp(-2 * t) * np.minimum(1, (t[-1] - t) / 0.05)
    return y / np.max(np.abs(y))


whole, middle = pluck(range(1, 13)), pluck(range(1, 13, 2))
silence = np.zeros(SR // 4)
write_wav("pluck.wav", 0.8 * np.concatenate([whole, silence, middle]), sr=SR)
write_wav("louder.wav", np.concatenate([a * middle for a in (0.2, 0.4, 0.8)]), sr=SR)
```

(a) The pitch is the same, A2, because the fundamental is still there. The timbre changes: without the even partials the note is hollow. If you hear the second note an octave higher, you kept the even partials and not the odd ones.

(b) The ear hears ratios, so each peak has to be the one before it times the same number. With a factor of 2 they are 0.2, 0.4 and 0.8, steps of 6 dB. Another factor is just as good. Equal differences, such as 0.2, 0.5 and 0.8, are steps of 8 and 4 dB, and the first one sounds larger. This is what the logarithm is for: it turns equal factors into equal steps.

</details>

**8.** The frets play the ratio 3/2 (a fifth) as 7 semitones, and the ratio 5/4 as 4. Multiply by 3/2 four times and come down two octaves. How many cents are you from 5/4? Then make the same trip on the frets. Where did the difference go, and what would you give up to have an exact 5/4?

<details markdown="1">
<summary>Solution to exercise 8</summary>

$(3/2)^4/4 = 81/64$, against $5/4 = 80/64$. The ratio of the two is 81/80, or 21.5 cents. So with exact fifths the note you reach is 21.5 cents too high.

On the frets, four fifths and two octaves down are $4\times700 - 2400 = 400$ cents, 13.7 above the exact 386.3. Each fifth is 1.96 cents short, four of them make 7.8, and $21.5 - 7.8 = 13.7$. To remove those 13.7 cents, each of the four fifths would have to be 3.4 cents shorter still, so all the fifths would get worse to make this note good. No tuning with 12 fixed notes makes every ratio exact.

</details>

## In this project

**A4 is 440 Hz, and offsets are cents.** `midi_to_hz` in [`src/chordp/synth/strings.py`](https://github.com/urielsv/ChordP/blob/main/src/chordp/synth/strings.py) computes the frequency of a note, and `cents_between` the distance between two frequencies. The code numbers notes with **MIDI**, the standard of electronic instruments: one number per semitone, with A4 = 69. The open strings are 40, 45, 50, 55, 59 and 64. A guitar tuned to another reference is described by one offset in cents for all the strings, plus one for each string ([glossary](../../glossary.md#tuning)).

**Partials are not assumed to be harmonics.** The formula $f_n = nf_1$ is for a perfectly flexible string. The synthesizer of [chapter 07](../07-string-physics-and-karplus-strong/README.md) uses a stiff one. Its first partials are within a cent or two of this chapter's, and the tenth can be 26 cents higher.

**Amplitudes stay plain numbers inside the core, and decibels appear at the edge.** The core returns amplitudes, and a plot converts them. A logarithm in the middle would make sums wrong, as in the case of the two guitars, and silence would be $-\infty$.

**Tests.** [`examples/test_sound_numbers.py`](examples/test_sound_numbers.py) checks the numbers of this chapter, and compares the note names with the project's own functions. There is no comparison with librosa here: these are definitions, one line each.

**Figures.** They are built in [`debugger/figures/sound.py`](https://github.com/urielsv/ChordP/blob/main/debugger/figures/sound.py), and these commands write them to `docs/figures/01-sound-pitch-and-decibels/`:

```bash
uv run python -m debugger.export pressure-wave       # --seed 1 scatters the dots in another way
uv run python -m debugger.export guitar-frequencies
uv run python -m debugger.export string-modes
uv run python -m debugger.export why-twelve
uv run python -m debugger.export missing-fundamental
uv run pytest docs/learn/01-sound-pitch-and-decibels
```

The export needs Chrome. If it is missing, run `uv run plotly_get_chrome` once.

## What goes wrong

- **Mixing up 10 and 20.** A peak that is half as high in a plot of amplitudes is 6 dB lower, not 3. If the values you hold are amplitudes or samples, it is 20.
- **A level without its reference.** "−20 dB" in a plot says nothing about how loud the guitar was. It is 20 dB under whatever was chosen as 0.
- **Taking the logarithm of silence.** `np.log10(0)` gives `-inf` and a warning, and a plot with such values comes out empty or badly scaled. Programs limit the smallest value first.
- **Taking the strongest partial for the note.** On a low guitar string the second or third partial is often stronger than the fundamental, and the answer comes out an octave or more too high.

## Summary

- A sound is a small pressure that changes with time. Its energy goes with the square of the pressure.
- The ear hears ratios. Pitch is measured in semitones and cents, $1200\log_2(f_2/f_1)$, and level in decibels, $20\log_{10}(p_\text{rms}/p_0)$.
- The energies of unrelated sounds add, so two equal ones make +3 dB.
- A string fixed at both ends vibrates at whole multiples of its fundamental, all at once. A light touch keeps only the partials with a node under the finger.
- Those partials are close to notes of the frets, and only the octaves are exact.

Everything in this chapter was a sum of sines, and sums of sines are hard to handle with sines alone: just adding two of them takes a formula you have to look up. The [next chapter](../02-complex-numbers-and-phasors/README.md) turns each sine into an arrow that spins, and then adding waves is adding arrows.

## Where to go next

Start here:

- *Video, 10 min.* CrashCourse, [Sound: Crash Course Physics #18](https://www.youtube.com/watch?v=qV4lR9EWGlY), 2016. Sound as a pressure wave, intensity and decibels, with animations.
- *Video, 5 min.* James Dann, [Standing Waves Part I: Demonstration](https://www.youtube.com/watch?v=-gr7KmTOrx0), 2010. A real string that goes from one arc to several as the frequency rises.
- *Video, 4 min.* minutephysics, [Why It's Impossible to Tune a Piano](https://www.youtube.com/watch?v=1Hqm0dYKUx4), 2015. The first side trip on a piano: the notes of the strings against 12 equal steps.
- *Web page with sounds.* University of New South Wales, [dB: What is a decibel?](https://www.animations.physics.unsw.edu.au/jw/dB.htm) Sound files that fall in steps of 3 dB and less, so that you can hear how small a decibel is. Also loudness, and level against distance.

Going deeper:

- *Web page.* University of New South Wales, [Strings, standing waves and harmonics](https://newt.phys.unsw.edu.au/jw/strings.html). Animations of the two travelling waves, and a discussion of tuning a guitar with harmonics and its problems.
- *Book, free online.* OpenStax, *University Physics Volume 1*, [16.6 Standing Waves and Resonance](https://openstax.org/books/university-physics-volume-1/pages/16-6-standing-waves-and-resonance) and [17.3 Sound Intensity](https://openstax.org/books/university-physics-volume-1/pages/17-3-sound-intensity). The physics of this chapter with more steps and problems.
- *Notebooks.* Müller, FMP Notebooks, [Frequency and Pitch](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C1/C1S3_FrequencyPitch.html) and [Dynamics, Intensity, and Loudness](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C1/C1S3_Dynamics.html). The same scales in Python, applied to recordings.
- *Web page.* Michael Rubinstein, [Why 12 notes to the Octave?](https://www.math.uwaterloo.ca/~mrubinst/tuning/12.html) Compares the notes of 12 and 19 equal steps with the pure ratios, one by one.

Original source:

- *Paper.* Fletcher and Munson, [Loudness, Its Definition, Measurement and Calculation](https://doi.org/10.1121/1.1915637), 1933 (paywalled). The classic measurement of equal-loudness curves.
- *Note, 2 pages.* Martin, [Decibel: The Name for the Transmission Unit](https://www.worldradiohistory.com/Archive-Bell-System-Technical-Journal/20s/Bell-1929a.o.pdf), Bell System Technical Journal, January 1929, at the start of the file (40 MB). The decibel was made for telephone lines: each stretch of cable multiplies the power by a number below 1, and with logarithms the losses add up.
