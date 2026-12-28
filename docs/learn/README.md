# The ChordP book

This book goes from "what is a sound wave" to a working detector of guitar notes. It assumes Calculus 1 and 2, basic Python, and an everyday idea of sound. It teaches everything else, starting with sound and decibels, and then complex numbers.

Read it in order: each chapter uses only what the earlier ones taught. The sections called *side trip* go further into something curious, and you can skip them. Have a terminal open, because every chapter has something to run.

*Planned* chapters are not written yet. Chapters 01, 02 and 04 teach from zero. The other chapters in Parts II and III exist as reference notes, and they are being rewritten the same way ([#61](https://github.com/urielsv/ChordP/issues/61)).

## Part I. Foundations

| # | Chapter | What it covers |
|---|---|---|
| 01 | [Sound, pitch and decibels](01-sound-pitch-and-decibels/README.md) | Pressure and energy, notes and cents, decibels, why one guitar note holds many frequencies |
| 02 | [Complex numbers and phasors](02-complex-numbers-and-phasors/README.md) | Rotation, Euler's formula, adding waves as arrows, beats, the average of a turning point |

## Part II. From sound to spectrum

| # | Chapter | What it covers |
|---|---|---|
| 03 | [Sampling and aliasing](03-sampling-and-aliasing/README.md) | Sample rate, Nyquist, test signals, WAV output |
| 04 | [The DFT, the FFT and phasors](04-dft-fft-and-phasors/README.md) | Finding a wave by multiplying and averaging, a DFT by hand, phasors, the radix-2 FFT and its cost |
| 05 | [Windows and spectral leakage](05-windows-and-spectral-leakage/README.md) | Hann, Hamming, Blackman, main lobe against side lobe, periodic against symmetric |
| 06 | [Time-frequency uncertainty](06-time-frequency-uncertainty/README.md) | The STFT, frames, hop and overlap, `center`, the `n_fft` trade-off, A/B against librosa |

## Part III. The guitar

| # | Chapter | What it covers |
|---|---|---|
| 07 | [String physics and Karplus-Strong](07-string-physics-and-karplus-strong/README.md) | Stiff strings, inharmonicity, waveguides, fractional delay, the guitar synths |

## Part IV. From spectrum to notes

| # | Chapter | What it covers |
|---|---|---|
| 08 | The constant-Q transform (*planned*, [#51](https://github.com/urielsv/ChordP/issues/51)) | Bins spaced like musical notes, a direct and a fast version |
| 09 | Onset detection (*planned*, [#52](https://github.com/urielsv/ChordP/issues/52)) | Spectral flux, an adaptive threshold, one event per strum |
| 10 | Median filters and HPSS (*planned*, [#53](https://github.com/urielsv/ChordP/issues/53)) | Splitting a clip into harmonic and percussive parts, the inverse STFT |
| 11 | The harmonic series and octave ambiguity (*planned*, [#54](https://github.com/urielsv/ChordP/issues/54)) | Finding several notes at once, and why octaves are hard |

## Part V. From notes to chords

| # | Chapter | What it covers |
|---|---|---|
| 12 | Intervals and scales (*planned*, [#72](https://github.com/urielsv/ChordP/issues/72)) | The distances between notes and their names, and how a scale chooses its notes |
| 13 | How chords are built (*planned*, [#72](https://github.com/urielsv/ChordP/issues/72)) | Which notes make a chord, and how it gets its name |

## Appendix. The tools

You don't need this to read the book. It explains how the repo is set up, for when you change its code.

| # | Chapter | What it covers |
|---|---|---|
| 00 | [How to use this repo](00-how-to-use-this-repo/README.md) | Tools, workflow, the core boundary and the [evaluation bench](00-how-to-use-this-repo/bench.md) |

## While you read

- The terms are in the [glossary](../glossary.md).
- To read the book as a website with rendered math and search, run `uv run zensical serve` and open <http://localhost:8000>.
- Writing or reviewing a chapter? Follow the [writing guide](../writing-guide.md).
