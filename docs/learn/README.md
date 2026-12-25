# Learning docs

One doc per feat, in reading order. Each doc is a folder, `NN-slug/`, and its `README.md` is the main page. The main page follows the template in [`docs/BRIEF.md`](../BRIEF.md) §5 and carries a reproducible command to regenerate its figures.

```
docs/learn/NN-slug/
  README.md        main page (BRIEF §5 template)
  <subpage>.md     optional deep dives, next to the README
  examples/        runnable, tested code
  notebooks/       marimo notebooks
docs/figures/NN-slug/   figures for the doc
```

| # | Doc | Phase | Topic |
|---|---|---|---|
| 00 | [How to use this repo](00-how-to-use-this-repo/README.md) | 0 | Tools, workflow, the core boundary and the [evaluation bench](00-how-to-use-this-repo/bench.md) |
| 01 | [Sampling and aliasing](01-sampling-and-aliasing/README.md) | 1 | Sample rate, Nyquist, test signals, WAV output |
| 02 | [The DFT, the FFT and phasors](02-dft-fft-and-phasors/README.md) | 1 | Phasors, the DFT as correlation, radix-2 FFT and its cost |
| 03 | [Windows and spectral leakage](03-windows-and-spectral-leakage/README.md) | 1 | Hann, Hamming, Blackman, main lobe against side lobe, periodic against symmetric |
| 04 | [Time-frequency uncertainty](04-time-frequency-uncertainty/README.md) | 1 | The STFT, frames, hop and overlap, `center`, the `n_fft` trade-off, A/B against librosa |
| 05 | [String physics and Karplus-Strong](05-string-physics-and-karplus-strong/README.md) | 1 | Stiff strings, inharmonicity, waveguides, fractional delay, the guitar synths |

The terms used in these docs are in [`GLOSSARY.md`](../glossary.md).
