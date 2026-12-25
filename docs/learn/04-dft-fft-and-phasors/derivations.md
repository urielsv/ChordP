# Derivations for chapter 04

Subpage of [04. The DFT, the FFT and phasors](README.md).

## Orthogonality of the phasors

Let $r = e^{i2\pi d/N}$ with $d$ an integer. The sum $\sum_{n=0}^{N-1} r^n$ is a geometric series.

- If $d \equiv 0 \pmod N$, then $r = 1$ and the sum is $N$.
- Otherwise $r \ne 1$ and $r^N = e^{i2\pi d} = 1$, so
$$\sum_{n=0}^{N-1} r^n = \frac{1 - r^N}{1 - r} = 0.$$

With $d = m - k$ this gives $\frac1N\sum_n e^{i2\pi(m-k)n/N} = [m \equiv k]$.

## A cosine in the DFT

For $x[n] = A\cos(2\pi m n/N + \varphi)$ with integer $0 < m < N/2$:

$$x[n] = \tfrac A2 e^{i\varphi} e^{i2\pi m n/N} + \tfrac A2 e^{-i\varphi} e^{-i2\pi m n/N}.$$

By orthogonality, $X[m] = \tfrac{AN}{2} e^{i\varphi}$, $X[N-m] = \tfrac{AN}{2} e^{-i\varphi}$ and every other bin is 0. So $|X[m]|/N = A/2$ and $\arg X[m] = \varphi$. The center of mass of the figure has length $A/2$ for the same reason.

If the frequency is not an integer number of cycles per window, the two phasors are not orthogonal to the probes and the energy spreads over every bin (spectral leakage).

## Radix-2 decomposition

Let $N$ be even and $W_N = e^{-i2\pi/N}$. Split the sum by the parity of $n$, with $n = 2r$ and $n = 2r+1$:

$$X[k] = \sum_{r=0}^{N/2-1} x[2r]\, W_N^{2rk} + \sum_{r=0}^{N/2-1} x[2r+1]\, W_N^{(2r+1)k}.$$

Since $W_N^{2} = W_{N/2}$,

$$X[k] = \underbrace{\sum_r x[2r]\, W_{N/2}^{rk}}_{E[k]} + W_N^{k} \underbrace{\sum_r x[2r+1]\, W_{N/2}^{rk}}_{O[k]}.$$

$E$ and $O$ are DFTs of length $N/2$. They are periodic in $k$ with period $N/2$, so $E[k+N/2] = E[k]$ and $O[k+N/2] = O[k]$. Also

$$W_N^{k+N/2} = W_N^{k}\, e^{-i\pi} = -W_N^{k}.$$

So for $0 \le k < N/2$:

$$X[k] = E[k] + W_N^k\,O[k], \qquad X[k+N/2] = E[k] - W_N^k\,O[k].$$

One twiddle product $W_N^k O[k]$ serves two outputs. This is the butterfly in `fft_radix2`.

## Solving the recurrence

$T(N) = 2T(N/2) + N/2$, $T(1) = 0$, $N = 2^p$. Divide by $N$ and let $S(p) = T(2^p)/2^p$:

$$S(p) = S(p-1) + \tfrac12, \qquad S(0) = 0 \;\Rightarrow\; S(p) = \tfrac p2.$$

So $T(N) = N\cdot\tfrac12\log_2 N$.
