# 02. Complex numbers and phasors

Play the A string open, and the low E pressed at the fifth fret. It is the same note. If one of the strings is a little out of tune, you don't hear two notes. You hear one, which swells and fades several times per second. Each string by itself is steady. Where does the pulse come from?

The answer takes a page of trigonometry, or one picture: two arrows that spin at almost the same speed. This chapter is about that picture. It turns every wave into a point that goes around a circle, and it needs a kind of number that knows how to turn. With those numbers, questions about waves that look like trigonometry become questions about arrows, and the central tool of the book, in [chapter 04](../04-dft-fft-and-phasors/README.md), fits in one line.

## Before you start

You need [chapter 01](../01-sound-pitch-and-decibels/README.md): frequency, amplitude, partials and samples. From calculus, you need the Taylor series of $e^x$, $\sin x$ and $\cos x$, and the chapter reminds you of them. You don't need to have seen complex numbers.

After this chapter you can:

- add two waves of the same frequency by drawing two arrows;
- multiply complex numbers and say what the product does to a point in the plane;
- explain where $e^{i\theta} = \cos\theta + i\sin\theta$ comes from;
- write a wave as a phasor, and a cosine as two phasors;
- say when the average of a turning point is zero, with an integral and with samples.

## The idea

A point goes around a circle of radius 1, counterclockwise, at a steady speed. It starts at the right, at 3 o'clock. Follow only its horizontal position, and then only its vertical position.

The figure shows the point after 0.15 of a turn, and on the right the two positions as the turn goes on. Find the blue and the orange bars of the left picture on the curves of the right.

![Left: a point on a circle, with its horizontal position in blue and its vertical position in orange. Right: the two positions against the number of turns. The horizontal one draws a cosine and the vertical one a sine, a quarter of a turn later.](../../figures/02-complex-numbers-and-phasors/rotation-to-waves.png)

The horizontal position is a cosine and the vertical one is a sine. They are two views of a single motion. That is why they have the same shape, and why one runs a quarter of a turn behind the other.

Now read the picture from right to left. Every pure wave is the shadow of a point that turns, and the point is simpler than the wave. A cosine speeds up, slows down and goes back. The point only turns. Its radius is the amplitude of the wave, its speed is the frequency, and the angle where it starts tells where in its cycle the wave begins. That starting angle is called the **phase**.

Two waves that sound together are two turning points, and we add them as arrows: put the start of the second arrow at the tip of the first. If both turn at the same speed, the whole figure turns as if it were rigid, and the sum is one more arrow that turns with them. So two waves of the same frequency always add up to one wave of that frequency. If the speeds differ a little, one arrow slowly gains on the other. At times they point the same way and the sum is long, and at times they point in opposite ways and cancel. That is the pulse of the two strings.

One last observation, and it will be the most useful one. Take the average position of a point that turns. After a full turn it has been on the left as much as on the right, and above as much as below. The average is the center of the circle. A point that doesn't turn has an average too: itself. **Averaging removes what turns and keeps what stands still.** Chapter 04 finds the notes in a recording with nothing else.

## An example by hand

Two waves of the same frequency sound together. The first has amplitude 3. The second has amplitude 4 and is a quarter of a turn late:

$$3\cos\theta + 4\cos(\theta - 90°).$$

How large is the sum? It can't be 7, because the two are never at their maximum at the same time.

Draw both arrows at the moment $\theta = 0$. The first one points to the right, from $(0,0)$ to $(3,0)$. The second one is a quarter of a turn behind, so it points down, and we start it at the tip of the first: from $(3,0)$ to $(3,-4)$. The sum goes from the origin to $(3,-4)$. Its length is

$$\sqrt{3^2 + 4^2} = 5,$$

and its angle is $-53.1°$, since $\tan 53.1° = 4/3$. So the drawing predicts

$$3\cos\theta + 4\cos(\theta - 90°) = 5\cos(\theta - 53.1°).$$

![Left: an arrow of length 3 to the right, an arrow of length 4 down from its tip, and their sum of length 5. Right: the two waves and their sum, which has amplitude 5 and its maximum at 53 degrees.](../../figures/02-complex-numbers-and-phasors/adding-phasors.png)

Check it at the four angles where the values need no calculator:

| $\theta$ | $3\cos\theta$ | $4\cos(\theta - 90°)$ | Sum | $5\cos(\theta - 53.1°)$ |
|---|---|---|---|---|
| 0° | 3 | 0 | 3 | 3 |
| 90° | 0 | 4 | 4 | 4 |
| 180° | −3 | 0 | −3 | −3 |
| 270° | 0 | −4 | −4 | −4 |

The maximum comes at 53.1°, between the maximum of the first wave and that of the second, and closer to the stronger one.

The amplitude of a sum therefore depends on the angle between the arrows. If the second wave were not late, we would have 7. If it were late by half a turn, 1. The same two sounds can add up to anything in between.

## The math

### Angles

The angle in the figure was in turns and the one in the example in degrees. For calculus there is a better unit. An angle in **radians** is the length of the arc that the point travels on a circle of radius 1, so a full turn is $2\pi$. This makes the derivatives simple. A point that turns by one radian per second moves one unit of length per second, and only with that unit are $\sin' = \cos$ and $\cos' = -\sin$, with no extra factor. The Taylor series of both need it for the same reason.

A wave of frequency $f$ makes $f$ turns per second, so after $t$ seconds its angle has grown by $2\pi ft$. We write a wave of amplitude $A$ and phase $\varphi$ as

$$A\cos(2\pi ft + \varphi).$$

A negative $\varphi$ means that the point starts behind, and the wave is late. In the example, $\varphi = -90° = -\pi/2$.

### Numbers that are points

A **complex number** $z = a + bi$ is a point of the plane. The **real part** $a$ is the horizontal coordinate, and the **imaginary part** $b$ is the vertical one. A real number is a point on the horizontal axis. The names are old and unfortunate, and nothing about the vertical axis is less real.

Two of them add coordinate by coordinate, which is the rule of the arrows. The sum of the example is $3 + (-4i) = 3 - 4i$. The **length** of a complex number is its distance to the origin, $|z| = \sqrt{a^2 + b^2}$, and its **angle** is measured from the horizontal axis, counterclockwise.

So far this is a pair of coordinates with another notation. The new thing is multiplication. Multiply as in ordinary algebra, with one extra rule:

$$i^2 = -1.$$

See what multiplying by $i$ does to a point:

$$i\,(a + bi) = ai + bi^2 = -b + ai.$$

The point $(a, b)$ went to $(-b, a)$. Try it on $(2, 1)$, which goes to $(-1, 2)$: same length, and a quarter of a turn counterclockwise. **Multiplying by $i$ is a quarter turn.** Two of them are half a turn, which takes $z$ to $-z$. That is all that $i^2 = -1$ says. No real number has the square $-1$ because no real number turns by a quarter: on a line there is only "stay" and "flip".

What about multiplying by any complex number? Take $w = 1 + 2i$ and $z = 2 + i$. Distribute, but only half way:

$$wz = (1 + 2i)\,z = 1\cdot z + 2\cdot iz.$$

This says: one copy of $z$, plus two copies of $z$ turned by a quarter. In the figure, look at the triangle on the right and compare it with the arrow $w$.

![Left: the arrows z = 2 + i and w = 1 + 2i. Right: an arrow equal to z, then an arrow twice as long and at a right angle to it, which end at 5i. The product is the arrow from the origin to 5i.](../../figures/02-complex-numbers-and-phasors/multiply-is-turn.png)

To reach $w$ you walk 1 to the right and 2 at a right angle. To reach $wz$ you walk 1 along $z$ and 2 at a right angle to it, in steps as long as $z$. It is the same drawing, with $z$ playing the part of the horizontal unit: turned by the angle of $z$ and enlarged by its length. So:

**When you multiply two complex numbers, the lengths multiply and the angles add.**

Here both lengths are $\sqrt5$ and the product has length 5. The angles are 26.6° and 63.4°, and $5i$ points at 90°.

A number of length 1 is then a pure rotation: multiplying by it turns a point and doesn't change its length. The point on the unit circle at angle $\theta$ is $\cos\theta + i\sin\theta$, and multiplying by it turns by $\theta$. What we lack is a good way to write it.

### Euler's formula

"Angles add when you multiply" is a familiar behaviour. Exponentials do that: $e^{x}e^{y} = e^{x+y}$. So the rotation by $\theta$ might be an exponential in $\theta$. To find out which one, take the Taylor series, which gives $e^x$ using only sums and products:

$$e^x = 1 + x + \frac{x^2}{2!} + \frac{x^3}{3!} + \frac{x^4}{4!} + \cdots$$

Sums and products are defined for complex numbers, so nothing prevents us from putting $x = i\theta$. We take the result as the *definition* of $e^{i\theta}$. The powers of $i$ go around in quarter turns, $1, i, -1, -i$, and then repeat:

$$e^{i\theta} = 1 + i\theta - \frac{\theta^2}{2!} - i\frac{\theta^3}{3!} + \frac{\theta^4}{4!} + i\frac{\theta^5}{5!} - \cdots$$

Each term is an arrow, turned by a quarter with respect to the one before it. The figure lays them one after another for $\theta = 2$. The orange arc has length 2. Follow the arrows and see where they end.

![A square spiral of arrows in the complex plane: 1 to the right, 2 up, 2 to the left, 1.33 down, 0.67 to the right and smaller ones after it. The spiral closes on a point of the unit circle, at the end of an arc of length 2 that starts at 1.](../../figures/02-complex-numbers-and-phasors/taylor-path.png)

The walk goes far outside the circle and comes back to end exactly on it, at an angle of 2 radians. The reason is in the two directions of the arrows. The horizontal ones are the terms without $i$, and the vertical ones those with $i$. Collect them:

$$e^{i\theta} = \left(1 - \frac{\theta^2}{2!} + \frac{\theta^4}{4!} - \cdots\right) + i\left(\theta - \frac{\theta^3}{3!} + \frac{\theta^5}{5!} - \cdots\right).$$

You know both series. The first is the cosine and the second is the sine:

$$e^{i\theta} = \cos\theta + i\sin\theta.$$

This is **Euler's formula**. The point at angle $\theta$ on the unit circle is $e^{i\theta}$. (Regrouping the terms of an infinite sum needs care, but here it is allowed: the factorials make the lengths of the terms, $\theta^n/n!$, add up to a finite number.)

There is a second way to see it, as a motion. Differentiate the series of $z(\theta) = e^{i\theta}$ term by term. The derivative of $(i\theta)^n/n!$ is $i$ times $(i\theta)^{n-1}/(n-1)!$, the term before it, so the whole series comes out multiplied by $i$:

$$z' = i\,z.$$

Think of $\theta$ as time, of $z$ as the position of a point and of $z'$ as its velocity. The velocity is the position after a quarter turn, so the point always moves at a right angle to the line that joins it with the origin. It never comes closer or goes farther. It goes around the circle. Its speed is $|z'| = |z| = 1$, so after a time $\theta$ it has traveled an arc of length $\theta$. An exponential with a real exponent grows because its velocity points outwards. With $i$ in the exponent, the velocity points sideways, and the growth becomes rotation.

The famous case is $\theta = \pi$: half a turn takes 1 to −1, so $e^{i\pi} = -1$.

### Phasors

Let the angle grow with time and the point turns. We call a point that turns on a circle around the origin a **phasor**:

$$a\,e^{i2\pi ft}.$$

It starts from $a$ at $t = 0$ and makes $f$ turns per second on a circle of radius $|a|$. The starting point is a complex number, and it holds two things at once. If $a = A e^{i\varphi}$, its length is the amplitude and its angle is the phase, because

$$A e^{i\varphi}\,e^{i2\pi ft} = A e^{i(2\pi ft + \varphi)}, \qquad \text{with real part } A\cos(2\pi ft + \varphi).$$

(Some books keep the name *phasor* for the fixed number $a$. Here it is the point that turns.)

Two properties do all the work from here to the end of the book.

**Multiplying by $e^{i\theta}$ turns by $\theta$.** With a minus sign, $e^{-i\theta}$ turns clockwise. We call that direction *backwards*.

**A cosine is two phasors that turn in opposite directions.** To get a real cosine you can take the real part of a phasor. You can also add to the phasor its mirror image, the one that turns backwards from the mirrored starting point. The figure shows the pair at one moment, each with length ½. Look at their vertical parts.

![Two arrows of length one half in the complex plane, one above the real axis and one below at the same angle. Their sum is an arrow on the real axis.](../../figures/02-complex-numbers-and-phasors/two-phasors.png)

The vertical parts cancel at every moment, and the sum slides along the real axis:

$$\cos\theta = \tfrac12 e^{i\theta} + \tfrac12 e^{-i\theta}.$$

This is the meaning of a *negative frequency*, which sounds absurd for a wave. For a phasor it is only the direction of the turn, and every real wave contains both directions in equal parts. Why prefer this to the real part? Because it is a sum. To multiply a sum by something, or to average it, you can treat each phasor separately and add the results. The real part does not allow that in a product: $i\cdot i = -1$, although the real part of each $i$ is 0. Chapter 04 multiplies and averages.

### Adding waves

The example by hand can now be done for any two waves of the same frequency:

$$A_1e^{i\varphi_1}\,e^{i2\pi ft} + A_2e^{i\varphi_2}\,e^{i2\pi ft} = \left(A_1e^{i\varphi_1} + A_2e^{i\varphi_2}\right)e^{i2\pi ft}.$$

The factor that turns comes out, and only the two starting points are left to add. That is the reason why the triangle turns as if it were rigid. In the example, $3 + 4e^{-i\pi/2} = 3 - 4i$, of length 5 and angle −53.1°.

If the frequencies differ, $f_1$ and $f_2$, take out the first phasor:

$$e^{i2\pi f_1t} + e^{i2\pi f_2t} = e^{i2\pi f_1t}\left(1 + e^{i2\pi (f_2 - f_1)t}\right).$$

This is the sum as seen by someone who rides on the first arrow. For them the first arrow stands still at 1, and the second one goes around it slowly, at the *difference* of the two frequencies. When the second arrow points the same way, the sum has length 2, and when it points the opposite way, 0. In between, the triangle with two sides of length 1 gives a length of $2\,|\cos(\pi(f_2 - f_1)t)|$.

The figure shows 110 Hz and 116 Hz together, with that length in red. Count the swells in half a second.

![A fast wave whose size swells and shrinks inside a red envelope between 2 and 0. The envelope touches zero at 0.08, 0.25 and 0.42 seconds.](../../figures/02-complex-numbers-and-phasors/beats.png)

There are three, which is 6 per second, the difference of the frequencies. These are **beats**, and they answer the question of the first paragraph. Two strings 1 Hz apart pulse once per second, whatever note they play.

### The average of a turning point

First with an integral. The average of a phasor over one turn is the integral over the turn, divided by its length. Since the derivative of $e^{i\theta}$ is $i\,e^{i\theta}$, its integral is $e^{i\theta}/i$:

$$\frac{1}{2\pi}\int_0^{2\pi} e^{i\theta}\,d\theta = \frac{1}{2\pi}\left[\frac{e^{i\theta}}{i}\right]_0^{2\pi} = \frac{1}{2\pi}\cdot\frac{1 - 1}{i} = 0.$$

The integral only depends on where the point starts and ends, and after a full turn that is the same place. The same holds for any whole number of turns, forwards or backwards. It does not hold if the turn is cut short. Over half a turn the average is $\frac1\pi\cdot\frac{-1-1}{i} = \frac{2i}{\pi}$, a point at a distance 0.637 from the center. Over 10 and a half turns, the ten whole ones contribute nothing and the half one is diluted: the distance is 0.637/21 = 0.030. A piece of a turn left over matters less the longer you listen, but it never goes away completely.

A computer has samples and no integral. Take $N$ samples of a phasor that makes $d$ turns in total, with $d$ a whole number. The sample number $n$, counted from 0, is at the angle $2\pi dn/N$, and the average is a sum:

$$\frac1N\sum_{n=0}^{N-1} e^{i2\pi dn/N}.$$

A sum usually only approximates an integral. This one is exact, even with very few samples. To see it without computing anything, turn the whole picture by one step, the angle from one sample to the next. Each point lands on the next one, and the last lands on the first, because $d$ turns end where they began. The set of points is the same as before, so its average is in the same place. But the picture has turned, so the average has turned with it. Only one point stays in its place when you turn around the origin, and it is the origin. The average is 0.

The figure shows three cases. In which ones does the argument fail?

![Three circles. Five points spread evenly over a turn, with their average at the center. Points over half a turn, with the average at height 0.64. Five points that all fall on the same place, with the average there too.](../../figures/02-complex-numbers-and-phasors/average-of-a-turn.png)

On the left, five samples of one turn average to zero. In the middle, the turn is cut in half: the last point does not land on the first, and the argument breaks. On the right is an exception that exists only with samples. If each step is a full turn, or several, then "turn the picture by one step" does nothing. The point has turned between the samples, but every sample finds it in the same place, and the average is 1, as if it had never moved. This happens when $d$ is a multiple of $N$. In all the other whole cases the average is zero.

Keep the exception in mind. The samples cannot distinguish a point that stands still from one that makes a full turn at each step, and the next chapter is about what that does to sound.

## The code

Python has complex numbers built in, and it writes $i$ as `1j`. The operations are the ones of this chapter:

```python
z, w = 2 + 1j, 1 + 2j
print(w * z)  # 5j
print(abs(3 - 4j))  # 5.0, the length
print((3 - 4j).conjugate())  # (3+4j), the mirror image
```

numpy does the same with whole arrays. `np.exp(1j * theta)` is the point at angle `theta`, `np.abs` gives lengths, and `np.angle` gives angles in radians. The functions of the chapter are in [`examples/phasor_tools.py`](examples/phasor_tools.py). To add waves of the same frequency, add their starting points:

```python
def add_waves(waves):
    total = sum(a * np.exp(1j * phi) for a, phi in waves)
    return float(np.abs(total)), float(np.angle(total))
```

`add_waves([(3, 0), (4, -np.pi / 2)])` returns 5.0 and −0.927 radians, which is −53.1°.

The average of a turning point is the sum of the last section, term by term:

```python
def average_turning(turns, samples):
    n = np.arange(samples)
    points = np.exp(2j * np.pi * turns * n / samples)
    return complex(np.mean(points))
```

With `average_turning(1, 5)` you get something like `-4e-17+2e-17j`, and not an exact zero. A computer keeps about 16 digits, and this is the rounding error of the last one. Compare with a small tolerance, never with `== 0`.

## Try it

### Move the average

The notebook draws $N$ samples of a phasor that makes the number of turns you choose, and their average in red.

```bash
uv run marimo edit docs/learn/02-complex-numbers-and-phasors/notebooks/average_of_a_turn.py
```

With $N = 8$, write down the length of the average that you expect for 1, 3, 7, 8 and 9 turns, and also for half a turn. Then move the slider.

<details markdown="1">
<summary>What you should see</summary>

It is 0 for 1, 3, 7 and 9 turns, and 1 for 8 turns. The pictures for 1 and 9 turns are identical, and the one for 7 turns has the same points as 1, visited in the opposite order.

For half a turn the length is 0.641. The integral gives 0.637. With a cut turn the sum is only an approximation, and it approaches the integral as you raise $N$.

</details>

### Hear two arrows

This command writes `beats.wav`. It has five pairs of pure tones, 3 seconds each. The lower tone is always 440 Hz, and the upper one is 1, 4, 15, 40 and 110 Hz above it.

```bash
uv run python docs/learn/02-complex-numbers-and-phasors/examples/phasor_tools.py
```

For each pair, write down how many swells per second the arrows predict and whether you expect to hear one tone or two. Then listen. The side trip about beats discusses what you heard.

## Side trips

You can skip these three. Later chapters don't need them.

### Side trip: from beats to two notes, and tuning by ear

The formula for the beats has no limits in it. Two tones of 440 and 550 Hz are also a wave that swells 110 times per second. Yet that is not what you hear in the last pair. In the file, the first two pairs are one tone that pulses. At 15 Hz the pulse is too fast to follow, and it becomes a rough, buzzing sound. At 110 Hz there are two clean notes. Somewhere in between, the ear stops adding the two arrows and starts to hear them apart.

Where exactly? There is no sharp line. A [page of the University of New South Wales](https://www.animations.physics.unsw.edu.au/jw/beats.htm) puts the end of the beats at 20 or 30 per second, and notes that beyond it some listeners hear two notes where others hear an unclear sound. It has more pairs to listen to. Plomp and Levelt [measured it in 1965](https://doi.org/10.1121/1.1909741) by asking people to judge how consonant, or smooth, pairs of pure tones were. The worst pairs were not the closest ones. They were those at about a quarter of what is called the *critical bandwidth*, the distance at which the ear treats two tones separately. That distance changes with the frequency, so the same interval can be smooth high on the neck and muddy on the low strings. These are averages over the opinions of people, about pure tones, so take the shape as solid and the numbers as approximate.

**Tuning by beats.** For a guitarist the slow end is the useful one. A difference of 0.2 Hz at 110 Hz is 3 cents, very hard to notice when the notes are played one after the other. Played together they pulse once every 5 seconds. Turn the peg until the pulse slows down and stops. With high partials it is better still: 0.2 Hz of error in the fundamental is 0.8 Hz in partial 4, and the pulse is four times faster.

That is what tuning with harmonics does. In [chapter 01](../01-sound-pitch-and-decibels/README.md) we saw that partial 4 of the low E and partial 3 of the A string are 329.63 and 330.00 Hz on a guitar tuned to the frets. Now we know what that sounds like: a pulse every 2.7 seconds. A player who waits for the pulse to stop leaves the A string 2 cents flat. A player who knows about it leaves the slow pulse where it is.

**The formula also works backwards.** Take one tone of 440 Hz and move its volume up and down 5 times per second, as the tremolo of an amplifier does. The tone is multiplied by $1 + \frac12\cos(2\pi\,5t)$, its volume. Write the slow cosine as two phasors, multiply, and the angles add:

$$\left(1 + \tfrac12\cos(2\pi\,5t)\right)\cos(2\pi\,440t) = \cos(2\pi\,440t) + \tfrac14\cos(2\pi\,445t) + \tfrac14\cos(2\pi\,435t).$$

A steady tone with a changing volume *is* three steady tones, at 435, 440 and 445 Hz. Neither description is more correct than the other. If you change the volume of a sound, you create frequencies that were not there. This will come back in [chapter 05](../05-windows-and-spectral-leakage/README.md), because cutting a piece out of a recording is also a change of volume.

### Side trip: the number that came from a cubic

It is often said that complex numbers were invented to solve $x^2 = -1$. But an equation without a solution can simply be left alone. Cardano played with one in 1545, multiplied $5 + \sqrt{-15}$ by $5 - \sqrt{-15}$ to get 40, and saw no use in it. What forced the issue was an equation that *does* have an ordinary solution:

$$x^3 = 15x + 4.$$

Put $x = 4$ and it works: $64 = 60 + 4$. The same book of Cardano has a formula for equations of this kind, and for this one it gives

$$x = \sqrt[3]{2 + \sqrt{-121}} + \sqrt[3]{2 - \sqrt{-121}}.$$

The formula goes through the square root of a negative number to reach a solution that is plainly there. Rafael Bombelli, in his *Algebra* of 1572, decided to go on and calculate. He wrote down rules to multiply such roots, among them the one that we write $i\cdot i = -1$, and looked for a number whose cube is $2 + 11i$. You can check the one he found:

$$(2 + i)^2 = 3 + 4i, \qquad (3 + 4i)(2 + i) = 6 - 4 + (3 + 8)i = 2 + 11i.$$

In the same way $(2 - i)^3 = 2 - 11i$. So the formula says $x = (2 + i) + (2 - i) = 4$. The imaginary parts cancel at the last moment, like the vertical parts of our two phasors, and what is left is real.

For more than two centuries they remained a device for calculating, without a picture. The plane with one real axis and one imaginary axis was presented by Caspar Wessel in 1797, and his subject was directions: he was looking for a way to calculate with segments that have a length and an angle. That is also our use. (The sources are the [MacTutor biography of Bombelli](https://mathshistory.st-andrews.ac.uk/Biographies/Bombelli/) and the [history of complex numbers](https://arxiv.org/abs/1904.05927) by Arredondo and Ramírez, which has the equation and Bombelli's table of rules.)

### Side trip: how a humbucker cancels the hum

A pickup is a magnet with a coil around it. The string, made of steel, moves in the magnetic field and changes it, and the change induces a voltage in the coil. But a coil responds to any magnetic field that changes, including the one from the electric wiring of the house. It changes 50 or 60 times per second, depending on the country, and that is the hum of a single-coil guitar.

The hum and the string are waves in the same wire, and you can't filter one out without touching the other: 60 Hz has partials at 120, 180, 240 Hz, all over the range of the guitar. Seth Lover, at Gibson, [applied for a patent in 1955](https://patents.google.com/patent/US2896491A/en) on another solution, with two coils and signs. Follow the phases:

- **Wind the second coil the other way.** Its voltage changes sign, so all that it picks up is turned by half a turn. For the hum, the sum of the two coils is $1 + e^{i\pi} = 0$. For the string it is also zero, so this step alone is useless.
- **Turn over the magnet of the second coil.** The hum doesn't come from the magnet, so nothing changes for it. The signal of the string does: it changes sign once more. Two half turns are a full turn, and the sum is $1 + e^{i2\pi} = 2$.

The hum cancels and the string doubles, which is +6 dB. In practice the cancellation is not perfect. If the hum in one coil is 5% stronger than in the other, 0.05 is left, −26 dB with respect to a single coil. For arrows to cancel they must have opposite directions *and* the same length.

There is a cost. The two coils are under different points of the string, so for the high partials they are not exactly in step, and some of the treble is lost in the sum. Chapter 07 is the place for what a pickup hears at each point of a string.

## Exercises

**1.** Compute $i\,(3 + 4i)$ and $(1 + i)^2$. For each one, say what happened to the length and to the angle, and check it with the rule "lengths multiply, angles add".

<details markdown="1">
<summary>Solution to exercise 1</summary>

$i(3 + 4i) = -4 + 3i$. The length is still 5, and the point has turned a quarter: $i$ has length 1 and angle 90°.

$(1 + i)^2 = 1 + 2i - 1 = 2i$. The number $1 + i$ has length $\sqrt2$ and angle 45°. The square has length $\sqrt2\cdot\sqrt2 = 2$ and angle 90°, which is $2i$.

</details>

**2.** (a) Two microphones record the same tone with amplitude 1. In the second recording the tone is late by a third of a turn. What are the amplitude and the phase of the sum? Draw the arrows first. (b) Three waves have the same frequency and amplitude, with phases 0°, 120° and 240°. What is their sum? Answer without computing. What about 7 waves with phases $k\cdot360°/7$?

<details markdown="1">
<summary>Solution to exercise 2</summary>

(a) The arrows are 1 and $e^{-i2\pi/3} = -\frac12 - \frac{\sqrt3}{2}i$. The sum is $\frac12 - \frac{\sqrt3}2i$, of length 1 and angle −60°. In the drawing, the two arrows and their sum make a triangle with three equal sides.

Two copies of a tone are no louder than one. If you mix two microphones placed at different distances from an amplifier, each frequency gets its own angle, some get louder and some disappear. Exercise 8 follows this.

(b) Zero in both cases. The starting points are spread evenly around the circle. Turn the picture by one step and the set of points doesn't change, so its sum doesn't change either, and only 0 stays in place when it is turned.

This is the argument of the average, used on several waves at one instant and not on one wave at several instants.

</details>

**3.** Rebuild Euler's formula on paper, with the chapter closed. (a) Put $x = i\theta$ in the series of $e^x$, up to $x^5$, and separate the terms with $i$ from the others. Which two functions are they? (b) Differentiate your terms one by one, and show that the derivative is $i$ times the series. (c) Now forget the series and keep only $z' = iz$, with $z = 1$ at $\theta = 0$. Write $z = a + bi$, find $a'$ and $b'$, and show that $a^2 + b^2$ never changes. What does that say about the point?

<details markdown="1">
<summary>Solution to exercise 3</summary>

(a) The powers of $i$ are $1, i, -1, -i, 1, i$. The terms without $i$ are $1 - \theta^2/2! + \theta^4/4!$, the start of the cosine. Those with $i$ are $\theta - \theta^3/3! + \theta^5/5!$, the start of the sine.

(b) The terms $1,\ i\theta,\ -\theta^2/2,\ -i\theta^3/6,\ \theta^4/24, \dots$ have the derivatives $0,\ i,\ -\theta,\ -i\theta^2/2,\ \theta^3/6, \dots$ Take $i$ out and $1,\ i\theta,\ -\theta^2/2,\ -i\theta^3/6, \dots$ is left, the same series.

(c) $iz = -b + ai$, so $a' = -b$ and $b' = a$. Then

$$(a^2 + b^2)' = 2aa' + 2bb' = -2ab + 2ab = 0.$$

It starts at 1 and stays at 1, so the point never leaves the unit circle. To check the two rules, put in $a = \cos\theta$ and $b = \sin\theta$: they are the derivatives you know.

</details>

**4.** Trigonometric identities come for free from $e^{i(a+b)} = e^{ia}e^{ib}$. (a) Expand both sides with Euler's formula to get $\cos(a+b)$ and $\sin(a+b)$. (b) Write each cosine as two phasors to show that $\cos a\cos b = \frac12\cos(a-b) + \frac12\cos(a+b)$. (Chapter 04 starts from this one.)

<details markdown="1">
<summary>Solution to exercise 4</summary>

(a) The right side is $(\cos a + i\sin a)(\cos b + i\sin b)$. Its real part is $\cos a\cos b - \sin a\sin b$, which is $\cos(a+b)$. Its imaginary part is $\sin a\cos b + \cos a\sin b$, which is $\sin(a+b)$.

(b) The product of $\frac12(e^{ia} + e^{-ia})$ and $\frac12(e^{ib} + e^{-ib})$ has four terms:

$$\tfrac14\left(e^{i(a+b)} + e^{-i(a+b)} + e^{i(a-b)} + e^{-i(a-b)}\right).$$

Each pair is twice a cosine, which gives the identity. In words, multiplying two waves gives a wave at the sum of the frequencies and one at the difference. It is the tremolo of the side trip.

</details>

**5.** A phasor makes $T$ turns, not necessarily a whole number. Use the integral to show that the length of its average is $|\sin(\pi T)|/(\pi T)$. Check it for $T = 1$ and for half a turn. For which $T$ is a 440 Hz tone averaged to zero, and how long must you listen for the first one?

<details markdown="1">
<summary>Solution to exercise 5</summary>

Let $\alpha = 2\pi T$ be the total angle. The average is

$$\frac1\alpha\int_0^\alpha e^{i\theta}\,d\theta = \frac{e^{i\alpha} - 1}{i\alpha}.$$

The numerator is the segment that joins 1 with the point at angle $\alpha$, a chord of the circle. Its length is $2|\sin(\alpha/2)| = 2|\sin(\pi T)|$. Divide by $\alpha = 2\pi T$ and you have the result. For $T = 1$ it is 0, and for $T = \frac12$ it is $1/(\pi/2) = 0.637$.

It is zero for every whole number of turns. The first is one period, 1/440 s = 2.27 ms. This curve, a sine that dies away as $1/T$, comes back in chapter 05, where the leftover piece of a turn is the whole problem.

</details>

**6.** (Python.) Three waves of 5 Hz have amplitudes 1, 0.8 and 0.5, and phases 0.3, 2.1 and −1.2 radians. Find the amplitude and phase of their sum with arrows. Then add the samples of the three waves over one second, with 1000 samples, and check that the maximum agrees.

<details markdown="1">
<summary>Solution to exercise 6</summary>

```python
import numpy as np

waves = [(1.0, 0.3), (0.8, 2.1), (0.5, -1.2)]
total = sum(a * np.exp(1j * phi) for a, phi in waves)
print(np.abs(total), np.angle(total))

t = np.arange(1000) / 1000
y = sum(a * np.cos(2 * np.pi * 5 * t + phi) for a, phi in waves)
print(y.max())
```

The amplitude is 0.898 and the phase 0.617. The maximum of the samples is the same to three decimals. It can be slightly smaller, because no sample has to fall exactly on the peak.

</details>

**7.** (Python.) Take $N = 8$ samples and print the length of the average for a phasor that makes 0, 1, 2, … 16 turns. Explain the result, and predict what −1 turns gives. Which numbers of turns, from 0 to 7, have the same sample points as −1, in the same order?

<details markdown="1">
<summary>Solution to exercise 7</summary>

```python
import numpy as np

n = np.arange(8)
for turns in range(17):
    print(turns, round(abs(np.mean(np.exp(2j * np.pi * turns * n / 8))), 3))
```

It prints 1 for 0, 8 and 16 turns, and 0 for the others. With 8 turns in 8 samples each step is a full turn.

−1 turns gives 0: a turn backwards is also a whole turn. It has the same samples as 7 turns. Seven eighths of a turn forwards, at each step, land in the same place as one eighth backwards.

</details>

**8.** A sound reaches you twice with the same strength: directly, and after bouncing on a wall, 1 ms later. For a tone of frequency $f$, what angle is there between the two arrows? Find the length of the sum as a function of $f$. Which frequencies disappear? What happens to a guitar note with a fundamental of 100 Hz?

<details markdown="1">
<summary>Solution to exercise 8</summary>

In 1 ms the tone makes $0.001f$ turns, so the copy is late by that much and the sum is $1 + e^{-i2\pi\,0.001f}$. As with the beats, its length is $2|\cos(\pi\cdot0.001f)|$.

It is zero when $0.001f$ is ½, 1½, 2½…: at 500, 1500, 2500 Hz and so on. At 0, 1000, 2000 Hz the two copies are in step and the length is 2.

A note of 100 Hz has partials at 100, 200, 300 Hz… The partials 5, 15, 25… disappear, and their neighbours get weaker. The note keeps its pitch, because the others are still there, and its timbre changes. A constant delay is a different angle for each frequency. This is called a *comb filter*, for the shape of its curve, and it is why a microphone near a wall or a table sounds hollow.

</details>

## In this project

**Phase is always the $\varphi$ of $A\cos(2\pi ft + \varphi)$.** Negative means late. The signal functions of the core, such as `sine` in [`src/chordp/synth/signals.py`](https://github.com/urielsv/ChordP/blob/main/src/chordp/synth/signals.py), use a sine and not a cosine: their `phase` is zero for a wave that starts at zero and goes up. A sine is a cosine a quarter of a turn late, so $\varphi$ is that phase minus $\pi/2$.

**We write $i$, and Python writes `1j`.** Engineers use $j$ because $i$ is the electric current for them. Many of the references do.

**`numpy.exp` is an allowed primitive.** The project writes its own signal processing, but not its own exponentials. Summing the Taylor series would be slower and would lose digits: for large angles the terms of the walk are huge before they cancel.

**Tests.** [`examples/test_phasor_numbers.py`](examples/test_phasor_numbers.py) checks the numbers of the chapter. There is nothing to compare with librosa.

**Figures.** They are built in [`debugger/figures/phasors.py`](https://github.com/urielsv/ChordP/blob/main/debugger/figures/phasors.py). None of them has a random part. These commands write them to `docs/figures/02-complex-numbers-and-phasors/`:

```bash
uv run python -m debugger.export rotation-to-waves
uv run python -m debugger.export adding-phasors
uv run python -m debugger.export multiply-is-turn
uv run python -m debugger.export taylor-path
uv run python -m debugger.export two-phasors
uv run python -m debugger.export beats
uv run python -m debugger.export average-of-a-turn
uv run pytest docs/learn/02-complex-numbers-and-phasors
```

## What goes wrong

- **Taking the length too early.** `abs(a) + abs(b)` is not `abs(a + b)`. Add the arrows first.
- **Degrees in the code.** `np.cos(90)` is −0.448, the cosine of 90 radians. numpy works in radians, so write `np.radians(90)` or $2\pi$ times the number of turns.
- **Losing the angle's quadrant.** The points $1 + i$ and $-1 - i$ have the same $b/a$, and `np.arctan(b / a)` gives 45° for both. `np.angle` looks at both signs and gives 45° and −135°.
- **An angle that jumps.** `np.angle` answers between −180° and 180°. A phasor that turns steadily seems to jump from 180° to −180° once per turn. Nothing happened to it: the two are the same direction.
- **Trusting the angle of zero.** A sum that should cancel leaves something like $10^{-17}$, and `np.angle` returns some angle for it, which means nothing. Look at the length first.

## Summary

- A pure wave is the horizontal position of a point that turns. The radius is the amplitude, and the starting angle is the phase.
- Multiplying complex numbers multiplies their lengths and adds their angles, and multiplying by $i$ is a quarter turn.
- $e^{i\theta} = \cos\theta + i\sin\theta$ is the point at angle $\theta$ on the unit circle. A cosine is half a phasor forwards plus half a phasor backwards.
- Waves add as arrows. With equal frequencies the sum is one wave, and with slightly different ones it beats at the difference.
- The average of a phasor over whole turns is zero, for an integral and for evenly spaced samples. The exception is a phasor that makes a full turn at every step.

That exception means that samples can take a fast wave for a slow one. The [next chapter](../03-sampling-and-aliasing/README.md) shows when it happens, what it sounds like, and how fast to sample to avoid it.

## Where to go next

Start here:

- *Video, 4 min.* 3Blue1Brown, [e^(iπ) in 3.14 minutes, using dynamics](https://www.youtube.com/watch?v=v0YEaeIClKY), 2019. The argument about the velocity, in motion.
- *Video, 6 min.* Welch Labs, [Imaginary Numbers Are Real [Part 1: Introduction]](https://www.youtube.com/watch?v=T647CGsuOVU), 2015. The first of a series of short videos. Parts 2 to 4 follow the history of the side trip, from Cardano's problem to Bombelli's solution.
- *Interactive page.* Better Explained, [A Visual, Intuitive Guide to Imaginary Numbers](https://betterexplained.com/articles/a-visual-intuitive-guide-to-imaginary-numbers/). The idea of $i$ as a quarter turn, told more slowly and with other examples.
- *Web page with sounds.* University of New South Wales, [Beats](https://www.animations.physics.unsw.edu.au/jw/beats.htm). Pairs of tones from slow beats to separate notes, and how to tune a guitar with them.

Going deeper:

- *Video, 51 min.* 3Blue1Brown, [What is Euler's formula actually saying?](https://www.youtube.com/watch?v=ZxYOEwM6Wbk) (Lockdown live math, episode 4), 2020. A lesson on what an exponential means when its exponent is not a real number.
- *Notebook.* Müller, FMP Notebooks, [Exponential Function](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C2/C2_ExponentialFunction.html). From the power series to Euler's formula, with figures in Python.
- *Book, free online.* Smith, *Mathematics of the Discrete Fourier Transform*, 2nd edition, 2007, [Proof of Euler's Identity](https://ccrma.stanford.edu/~jos/mdft/Proof_Euler_s_Identity.html). Builds it from zero, starting from what an exponent is. It writes $j$ for $i$.

Original source:

- *Book, in Latin.* Euler, [*Introductio in analysin infinitorum*, volume 1](https://scholarlycommons.pacific.edu/euler-works/101/), 1748. Euler's textbook on functions and infinite series, with a chapter on the exponential.
- *Patent.* Lover, [Magnetic pickup for stringed musical instrument](https://patents.google.com/patent/US2896491A/en), filed in 1955 and granted in 1959. Figures 5 and 6 show how the two coils are connected.
