# ChordP

A guitar voicing detector built from scratch to learn DSP, MIR and guitar physics. Code and this glossary are in English; each term lists its Spanish name (_ES_), used in `docs/learn/`.

## Music and guitar

**Note**:
A pitch with its octave, written in scientific pitch notation (`A2`, `C#4`).
_ES_: nota
_Avoid_: tone, pitch (alone)

**Pitch class**:
A **Note** without its octave (`A`, `C#`); one of 12.
_ES_: clase de nota
_Avoid_: chroma (reserved for the chroma feature)

**Chord name**:
The label of a set of **Notes**: root, quality, extensions, omitted notes and inversion (`Amaj7/E`, `Amaj9 (no 5)`).
_ES_: nombre del acorde
_Avoid_: chord (alone, when the label is meant)

**Voicing**:
The specific **Notes**, with octaves, that sound together for one chord.
_ES_: voicing (sin traducir)
_Avoid_: chord shape

**Position**:
One (string, fret) pair on the fretboard; fret 0 is the open string.
_ES_: posición (cuerda, traste)

**Fingering**:
A set of **Positions** that produces a **Voicing**. A **Voicing** usually has several candidate **Fingerings**, ranked by probability.
_ES_: digitación
_Avoid_: shape, grip, tab

## Tuning

**Cents**:
Unit of pitch deviation: 1/100 of an equal-temperament semitone. A frequency $f$ deviates $1200\log_2(f/f_{ET})$ cents from its **Note**.
_ES_: cents

**Global offset**:
The tuning deviation shared by every string ($\mu_g$), e.g. a guitar tuned to A=442.
_ES_: offset global

**String offset**:
The tuning deviation of one string ($\delta_s$), on top of the **Global offset**.
_ES_: offset de cuerda

**Intonation**:
The extra deviation at a given **Position** ($\eta(s,k)$), caused by bridge compensation and finger pressure.
_ES_: entonación

**Inharmonicity**:
How far a string's partials sit above integer multiples of $f_0$, measured by the coefficient $B$ in $f_n = n f_0\sqrt{1+Bn^2}$.
_ES_: inarmonicidad

## Project

**Core**:
The `chordp` package: our own implementation of every pipeline step, on top of numpy.
_ES_: núcleo

**Oracle**:
librosa, used only to check the **Core** in A/B tests, never imported by it.
_ES_: oráculo
_Avoid_: reference implementation, baseline

**A/B test**:
A test comparing a **Core** result with the **Oracle**'s within a documented tolerance.
_ES_: test A/B

**Learning doc**:
A Spanish doc in `docs/learn/` that explains the problem, math, physics and code behind one feat, with a reproducible figure.
_ES_: doc de aprendizaje

**Synthetic bench**:
Seeded synthetic guitar audio (Karplus-Strong) with exact ground truth, used to test and measure the pipeline.
_ES_: banco sintético
_Avoid_: test bench, synthetic dataset

**Phase**:
One row of the roadmap in `docs/BRIEF.md` §8, specified as a parent issue with its tickets.
_ES_: fase
