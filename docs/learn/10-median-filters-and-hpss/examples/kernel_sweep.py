"""The separation scores of chapter 10: kernels, power and margin, against a known truth.

    uv run python docs/learn/10-median-filters-and-hpss/examples/kernel_sweep.py

Everything is seeded. The test signals are a held chord plus noise bursts, so both parts are
known. Scores are SDR in dB, harmonic / percussive.
"""

from itertools import product

import numpy as np
from separation import SR, energy_share, sdr_db, separate

from chordp.dsp.hpss import HpssConfig
from chordp.dsp.stft import RealArray
from chordp.synth.chord import ChordConfig, render_chord
from debugger.figures.hpss import chord_and_clicks
from debugger.settings import PRESETS

KERNELS = (5, 9, 17, 31, 61, 101)
POWERS = (0.5, 1.0, 2.0, 4.0, 8.0)
MARGINS = (1.0, 1.5, 2.0, 3.0, 5.0)
COMPARED = ((9, 31), (17, 17), (17, 31), (31, 31))  # (31, 31) is librosa's default


def scores(tones: RealArray, clicks: RealArray, config: HpssConfig) -> tuple[float, float]:
    harmonic, percussive = separate(tones + clicks, config)
    return sdr_db(tones, harmonic), sdr_db(clicks, percussive)


def many_clips() -> list[tuple[RealArray, RealArray]]:
    """36 clips: 3 chords, 2 synths, 2 seeds and 3 click levels."""
    clips = []
    chords = ("C major", "E minor", "G major")
    for chord, synth, seed in product(chords, ("additive", "karplus-strong"), (0, 1)):
        config = ChordConfig(positions=PRESETS[chord], synth=synth, strum_ms=0.0)
        tones, _ = render_chord(config, sr=SR, seed=seed)
        _, clicks = chord_and_clicks(seed)
        clips += [(tones, level * clicks) for level in (0.2, 1.0, 3.0)]
    return clips


def main() -> None:
    tones, clicks = chord_and_clicks(0)
    print("One clip (C major and five bursts). Rows: harmonic kernel. Columns: percussive kernel.")
    print("     " + "".join(f"{k:>13}" for k in KERNELS))
    for harmonic in KERNELS:
        row = (scores(tones, clicks, HpssConfig(harmonic, k)) for k in KERNELS)
        print(f"{harmonic:>5}" + "".join(f"{h:6.1f}/{p:6.1f}" for h, p in row))
    print("\nPower (kernels 17 and 31, margin 1)")
    for power in POWERS:
        h, p = scores(tones, clicks, HpssConfig(power=power))
        print(f"  {power:>4}: {h:5.1f} / {p:5.1f}")
    print("\nMargin (power 2), and the energy that neither part gets")
    for margin in MARGINS:
        harmonic, percussive = separate(tones + clicks, HpssConfig(margin=margin))
        h, p = sdr_db(tones, harmonic), sdr_db(clicks, percussive)
        left = energy_share(tones + clicks - harmonic - percussive, tones + clicks)
        print(f"  {margin:>4}: {h:5.1f} / {p:5.1f}   left out {100 * left:4.1f} %")
    print("\nMean over 36 clips")
    clips = many_clips()
    for kernels in COMPARED:
        h, p = np.mean([scores(t, c, HpssConfig(*kernels)) for t, c in clips], axis=0)
        print(f"  {kernels}: {h:5.1f} / {p:5.1f}")


if __name__ == "__main__":
    main()
