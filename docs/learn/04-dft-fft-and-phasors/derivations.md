# Derivations for chapter 04

Subpage of [04. The DFT, the FFT and phasors](README.md). The chapter gives each of these results with a reason or a picture. Here they are again as algebra. You can skip the page and lose nothing that later chapters need.

## Euler's formula with Taylor series

The series of the exponential is $e^x = 1 + x + \frac{x^2}{2!} + \frac{x^3}{3!} + \cdots$. Put $x = i\theta$. The powers of $i$ repeat every four, $1, i, -1, -i$, so the terms without $i$ and the terms with $i$ separate:

$$e^{i\theta} = \left(1 - \frac{\theta^2}{2!} + \frac{\theta^4}{4!} - \cdots\right) + i\left(\theta - \frac{\theta^3}{3!} + \frac{\theta^5}{5!} - \cdots\right).$$

The two parentheses are the series of $\cos\theta$ and $\sin\theta$. Differentiate the series of $e^{i\theta}$ term by term and you also recover the rule that defined it in the chapter, $z' = i\,z$.

## Orthogonality of the phasors

A phasor that makes $d$ turns in $N$ samples, with $d$ a whole number, sums to

$$\sum_{n=0}^{N-1} e^{i2\pi dn/N} = \begin{cases} N & \text{if } d \text{ is a multiple of } N, \\ 0 & \text{otherwise.} \end{cases}$$

Call $r = e^{i2\pi d/N}$ the turn between two samples. The terms are $1, r, r^2, \dots$, a geometric series.

- If $d$ is a multiple of $N$, each step is a whole number of turns, so $r = 1$ and the sum is $N$.
- Otherwise $r \ne 1$, and $r^N = e^{i2\pi d} = 1$ because after $N$ samples the phasor has made $d$ full turns. So

$$\sum_{n=0}^{N-1} r^n = \frac{1 - r^N}{1 - r} = 0.$$

In the chapter, $d = m - k$: the turns of the signal minus the turns of the probe.

## A cosine in the DFT

Take $x[n] = A\cos(2\pi mn/N + \varphi)$, with $m$ a whole number and $0 < m < N/2$. As two phasors,

$$x[n] = \tfrac A2 e^{i\varphi}\, e^{i2\pi mn/N} + \tfrac A2 e^{-i\varphi}\, e^{-i2\pi mn/N}.$$

The first one makes $m$ turns. The second makes $-m$, which has the same samples as $N - m$. By the previous result each one gives $N$ times its starting point in its own bin, and zero in all the others:

$$X[m] = \tfrac{AN}{2} e^{i\varphi}, \qquad X[N-m] = \tfrac{AN}{2} e^{-i\varphi}.$$

If the wave doesn't make a whole number of turns, $r^N \ne 1$ and the sum above is not zero for any probe. The wave appears in every bin (spectral leakage, chapter 05).

## The inverse DFT

Put the definition of $X[k]$ into the formula for the inverse. The sum inside $X[k]$ needs its own index, $m$:

$$\frac1N\sum_{k=0}^{N-1} X[k]\,e^{i2\pi kn/N} = \frac1N\sum_{k=0}^{N-1}\sum_{m=0}^{N-1} x[m]\,e^{-i2\pi km/N}\,e^{i2\pi kn/N}.$$

Both sums are finite, so they can be done in the other order. Add over $k$ first:

$$\sum_{m=0}^{N-1} x[m]\left(\frac1N\sum_{k=0}^{N-1} e^{i2\pi (n-m)k/N}\right).$$

The parenthesis is the orthogonality sum, now over $k$. It is 1 when $m = n$ and 0 for every other $m$, so only $x[n]$ is left.

## The radix-2 split

Let $N$ be even. Write the even positions as $n = 2r$ and the odd ones as $n = 2r + 1$, with $r$ from 0 to $N/2 - 1$:

$$X[k] = \sum_r x[2r]\, e^{-i2\pi k(2r)/N} + \sum_r x[2r+1]\, e^{-i2\pi k(2r+1)/N}.$$

The first exponent is $-i2\pi kr/(N/2)$, the probe of a DFT of length $N/2$, so the first sum is $E[k]$, the DFT of the even samples. The second exponent is the same plus $-i2\pi k/N$, which doesn't depend on $r$. It comes out of the sum as the twiddle factor and leaves $O[k]$, the DFT of the odd samples:

$$X[k] = E[k] + e^{-i2\pi k/N}\,O[k].$$

A DFT of length $N/2$ repeats after $N/2$ bins, so $E[k + N/2] = E[k]$ and $O[k + N/2] = O[k]$. The twiddle factor changes sign:

$$e^{-i2\pi (k + N/2)/N} = e^{-i2\pi k/N}\, e^{-i\pi} = -e^{-i2\pi k/N}.$$

So for $0 \le k < N/2$:

$$X[k] = E[k] + e^{-i2\pi k/N}\,O[k], \qquad X[k+N/2] = E[k] - e^{-i2\pi k/N}\,O[k].$$

One product serves two outputs. Other texts call this pair of operations a *butterfly*, for the shape of its diagram.

## The cost of the FFT

Let $T(N)$ be the number of multiplications for length $N$. Reading `fft_radix2`, there are two calls of length $N/2$ and one line with $N/2$ multiplications, and a call of length 1 does none:

$$T(N) = 2\,T(N/2) + \tfrac N2, \qquad T(1) = 0.$$

Divide by $N$, and the factor 2 goes away:

$$\frac{T(N)}{N} = \frac{T(N/2)}{N/2} + \frac12.$$

So the cost per sample grows by ½ each time the length doubles. From 1 to $N$ there are $\log_2 N$ doublings, and $T(N) = \frac N2\log_2 N$. Each doubling also takes $N$ additions, two per product, so there are $N\log_2 N$ of them. The function `multiplications_radix2` counts with the same recursion, and the tests check it against this formula from $N = 2$ to $1024$.
