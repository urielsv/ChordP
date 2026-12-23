"""Strummed chords: a config and a seed in, a clip and its exact ground truth out."""

import json
from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np

from chordp.synth.additive import additive_string
from chordp.synth.karplus_strong import karplus_strong
from chordp.synth.signals import Signal, num_samples
from chordp.synth.strings import (
    NUM_STRINGS,
    midi_note,
    midi_to_hz,
    string_inharmonicity,
)

SCHEMA_VERSION = 1
PEAK = 0.9  # the clip is scaled so that its largest sample is PEAK


@dataclass(frozen=True)
class NoteTruth:
    """Ground truth of one note. Field names and units are a stable schema (version 1).

    `f0` is the f0 of f_n = n f0 sqrt(1 + B n^2), so the first partial sits at f0 sqrt(1 + B).
    `cents_offset` is the string's detune: 1200 log2(f0 / f_ET), with f_ET the equal-temperament
    frequency of `midi` (A4 = 440 Hz).
    """

    string: int
    fret: int
    midi: int
    onset_s: float
    f0_hz: float
    inharmonicity: float
    cents_offset: float


@dataclass(frozen=True)
class ChordConfig:
    """Everything that defines a clip except the seed.

    `positions` are (string, fret) pairs, at most one per string. `strum_ms` is the delay between
    consecutive strings; `direction` "down" plays the lowest string first, "up" the highest.
    `detune_cents` has one entry per string (index 0 is the lowest string).
    """

    positions: tuple[tuple[int, int], ...]
    synth: Literal["additive", "karplus-strong"] = "additive"
    strum_ms: float = 20.0
    direction: Literal["down", "up"] = "down"
    detune_cents: tuple[float, ...] = field(default=(0.0,) * NUM_STRINGS)
    duration: float = 2.0
    decay_time: float = 3.0
    inharmonicity_scale: float = 1.0  # multiplies the modelled B of every string


def _validate(config: ChordConfig) -> None:
    if not config.positions:
        raise ValueError("positions must not be empty")
    strings = [s for s, _ in config.positions]
    if len(set(strings)) != len(strings):
        raise ValueError("positions must have at most one fret per string")
    for s, k in config.positions:
        midi_note(s, k)
    if len(config.detune_cents) != NUM_STRINGS:
        raise ValueError(
            f"detune_cents needs {NUM_STRINGS} entries, got {len(config.detune_cents)}"
        )
    if config.strum_ms < 0.0:
        raise ValueError(f"strum_ms must not be negative, got {config.strum_ms}")
    if config.direction not in ("down", "up"):
        raise ValueError(f"direction must be 'down' or 'up', got {config.direction!r}")
    if config.inharmonicity_scale < 0.0:
        raise ValueError("inharmonicity_scale must not be negative")


def plan_notes(config: ChordConfig) -> tuple[NoteTruth, ...]:
    """The ground truth of a config, in strum order. It needs no seed and renders no audio."""
    _validate(config)
    ordered = sorted(config.positions, reverse=config.direction == "up")
    notes: list[NoteTruth] = []
    for k, (string, fret) in enumerate(ordered):
        midi = midi_note(string, fret)
        cents = config.detune_cents[string]
        notes.append(
            NoteTruth(
                string=string,
                fret=fret,
                midi=midi,
                onset_s=k * config.strum_ms / 1000.0,
                f0_hz=midi_to_hz(midi) * 2.0 ** (cents / 1200.0),
                inharmonicity=string_inharmonicity(string, fret) * config.inharmonicity_scale,
                cents_offset=cents,
            )
        )
    return tuple(notes)


def render_chord(
    config: ChordConfig, *, sr: int, seed: int
) -> tuple[Signal, tuple[NoteTruth, ...]]:
    """Render a strummed chord. The same (config, sr, seed) gives the same samples bit for bit.

    A note starts at round(onset_s * sr) and rings until the clip ends. The clip is scaled to a
    peak of 0.9, so it never clips in the WAV writer.
    """
    notes = plan_notes(config)
    rng = np.random.default_rng(seed)
    total = num_samples(sr, config.duration)
    y = np.zeros(total, dtype=np.float64)
    for note in notes:
        start = round(note.onset_s * sr)
        if start >= total:
            continue
        length = (total - start) / sr
        if config.synth == "additive":
            voice = additive_string(
                note.f0_hz,
                note.inharmonicity,
                sr=sr,
                duration=length,
                rng=rng,
                decay_time=config.decay_time,
            )
        else:
            voice = karplus_strong(
                note.f0_hz,
                note.inharmonicity,
                sr=sr,
                duration=length,
                rng=rng,
                decay_time=config.decay_time,
            )
        y[start : start + len(voice)] += voice[: total - start]
    peak = float(np.max(np.abs(y))) if total else 0.0
    if peak > 0.0:
        y *= PEAK / peak
    return y, notes


def truth_to_json(notes: tuple[NoteTruth, ...]) -> str:
    """Serialize ground truth: {"schema_version": 1, "notes": [{...}, ...]}."""
    return json.dumps({"schema_version": SCHEMA_VERSION, "notes": [asdict(n) for n in notes]})


def truth_from_json(text: str) -> tuple[NoteTruth, ...]:
    """Inverse of `truth_to_json`. Raises ValueError on another schema version."""
    data = json.loads(text)
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version {data.get('schema_version')!r}")
    return tuple(NoteTruth(**n) for n in data["notes"])
