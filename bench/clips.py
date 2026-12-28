"""The seeded set of clips: common voicings, single notes, octave pairs and detuned strings.

Every category is rendered with both synths. A clip is a progression of one category. The seed
picks the strum speeds, the detunes and the noise of the synths.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from chordp.synth.chord import ChordConfig
from chordp.synth.progression import ProgressionConfig, Strum

BENCH_SEED = 0
SAMPLE_RATE = 22_050
STRUM_S = 1.0  # each strum rings for this long, then the next one starts
MAX_DETUNE_CENTS = 30.0
MIN_DETUNE_CENTS = 5.0

Positions = tuple[tuple[int, int], ...]
Synth = Literal["additive", "karplus-strong"]
SYNTHS: tuple[Synth, ...] = ("additive", "karplus-strong")


def _shape(*frets: int | None) -> Positions:
    """A chord chart, lowest string first: `_shape(None, 0, 2, 2, 1, 0)` is open A minor."""
    return tuple((string, fret) for string, fret in enumerate(frets) if fret is not None)


x = None
OPEN_CHORDS = (
    _shape(0, 2, 2, 1, 0, 0),  # E
    _shape(x, 0, 2, 2, 2, 0),  # A
    _shape(x, x, 0, 2, 3, 2),  # D
    _shape(3, 2, 0, 0, 0, 3),  # G
    _shape(x, 3, 2, 0, 1, 0),  # C
    _shape(x, 0, 2, 2, 1, 0),  # Am
    _shape(0, 2, 2, 0, 0, 0),  # Em
    _shape(x, x, 0, 2, 3, 1),  # Dm
)
BARRE_CHORDS = (
    _shape(1, 3, 3, 2, 1, 1),  # F
    _shape(3, 5, 5, 3, 3, 3),  # Gm
    _shape(x, 2, 4, 4, 3, 2),  # Bm
    _shape(x, 3, 5, 5, 5, 3),  # C
    _shape(5, 7, 7, 6, 5, 5),  # A
    _shape(x, 7, 9, 9, 8, 7),  # Em
)
SINGLE_NOTES = tuple(
    ((position),) for position in ((0, 0), (0, 5), (1, 3), (2, 7), (3, 2), (4, 1), (5, 0), (5, 12))
)
OCTAVE_PAIRS: tuple[Positions, ...] = (
    ((0, 0), (2, 2)),  # E2 E3
    ((1, 0), (3, 2)),  # A2 A3
    ((0, 3), (3, 0)),  # G2 G3
    ((2, 0), (4, 3)),  # D3 D4
    ((3, 0), (5, 3)),  # G3 G4
    ((1, 3), (4, 1)),  # C3 C4
)


@dataclass(frozen=True)
class Clip:
    """One progression of the bench and the seed that renders it."""

    name: str
    category: str
    synth: Synth
    config: ProgressionConfig
    seed: int


def _progression(
    voicings: Sequence[Positions], synth: Synth, rng: np.random.Generator, *, detuned: bool
) -> ProgressionConfig:
    strums: list[Strum] = []
    for i, positions in enumerate(voicings):
        detune = np.zeros(6)
        if detuned:
            sizes = rng.uniform(MIN_DETUNE_CENTS, MAX_DETUNE_CENTS, size=6)
            detune = sizes * rng.choice((-1.0, 1.0), size=6)
        chord = ChordConfig(
            positions,
            synth=synth,
            strum_ms=float(rng.uniform(10.0, 30.0)),
            direction="down" if i % 2 == 0 else "up",
            detune_cents=tuple(float(c) for c in detune),
            duration=STRUM_S,
        )
        strums.append(Strum(i * STRUM_S, chord))
    return ProgressionConfig(tuple(strums))


def bench_clips(seed: int = BENCH_SEED) -> tuple[Clip, ...]:
    """The bench set. The same seed gives the same clips."""
    categories = (
        ("open chords", OPEN_CHORDS, False),
        ("barre chords", BARRE_CHORDS, False),
        ("single notes", SINGLE_NOTES, False),
        ("octave pairs", OCTAVE_PAIRS, False),
        ("detuned", OPEN_CHORDS, True),
    )
    rng = np.random.default_rng(seed)
    return tuple(
        Clip(
            name=f"{category}, {synth}",
            category=category,
            synth=synth,
            config=_progression(voicings, synth, rng, detuned=detuned),
            seed=int(rng.integers(2**31)),
        )
        for category, voicings, detuned in categories
        for synth in SYNTHS
    )


RANDOM_STRUMS = 12  # per number of strings and per synth
RANDOM_MAX_BASE_FRET = 9
RANDOM_FRET_SPAN = 4


def random_clips(seed: int = BENCH_SEED) -> tuple[Clip, ...]:
    """Random voicings: 1 to 6 neighbouring strings, frets inside a hand span, half of them detuned.

    The bench has the same few chords for every seed, and all its chords hold octaves. Here the
    seed picks the voicings too, so an estimator can be developed on some seeds and measured on
    others, with and without octaves.
    """
    rng = np.random.default_rng(seed)
    clips: list[Clip] = []
    for size in range(1, 7):
        for synth in SYNTHS:
            strums: list[Strum] = []
            for i in range(RANDOM_STRUMS):
                lowest = int(rng.integers(0, 7 - size))
                base = int(rng.integers(0, RANDOM_MAX_BASE_FRET + 1))
                frets = base + rng.integers(0, RANDOM_FRET_SPAN, size=size)
                detune = rng.uniform(-MAX_DETUNE_CENTS, MAX_DETUNE_CENTS, size=6) * (i % 2)
                chord = ChordConfig(
                    tuple((lowest + k, int(fret)) for k, fret in enumerate(frets)),
                    synth=synth,
                    strum_ms=float(rng.uniform(10.0, 30.0)),
                    direction="down" if rng.random() < 0.5 else "up",
                    detune_cents=tuple(float(c) for c in detune),
                    duration=STRUM_S,
                )
                strums.append(Strum(i * STRUM_S, chord))
            category = f"{size} string" + ("s" if size > 1 else "")
            config = ProgressionConfig(tuple(strums))
            clip_seed = int(rng.integers(2**31))
            clips.append(Clip(f"{category}, {synth}", category, synth, config, clip_seed))
    return tuple(clips)
