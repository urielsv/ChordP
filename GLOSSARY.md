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

## Project

**Core**:
The `chordp` package: our own implementation of every pipeline step, on top of numpy.

**Oracle**:
librosa, used only to check the **Core** in A/B tests, never imported by it.
_Avoid_: reference implementation, baseline

**A/B test**:
A test comparing a **Core** result with the **Oracle**'s within a documented tolerance.

**Learning doc**:
A doc in `docs/learn/` that explains the problem, math, physics and code behind one feat, with a reproducible figure.

**Synthetic bench**:
Seeded synthetic guitar audio (Karplus-Strong) with exact ground truth, used to test and measure the pipeline.
_Avoid_: test bench, synthetic dataset

**Phase**:
One row of the roadmap in `docs/BRIEF.md` §8, specified as a parent issue with its tickets.

**Notebook**:
A marimo notebook stored as a plain `.py` file in a learning doc's `notebooks/` folder. It is linted, type-checked and run by pytest through its `test_*` cells.
_Avoid_: Jupyter notebook, `.ipynb`
