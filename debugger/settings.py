"""Debugger settings: the controls, their mapping onto the core configs and the URL query string.

Everything here is plain Python with no Dash import, so callbacks stay thin wrappers and the
mapping is unit tested without a browser. A `Settings` value is the single source of truth: the
controls are built from it, the URL is built from it and the clip is rendered from it.
"""

from dataclasses import dataclass, field
from typing import Literal, cast, get_args
from urllib.parse import parse_qs, urlencode

from chordp.dsp.stft import StftConfig
from chordp.dsp.windows import WINDOW_NAMES, WindowName
from chordp.synth.chord import ChordConfig
from chordp.synth.strings import NUM_STRINGS
from debugger.flags import AnyFlag, Value, non_default

Synth = Literal["additive", "karplus-strong"]
Direction = Literal["down", "up"]
Positions = tuple[tuple[int, int], ...]

SYNTHS: tuple[Synth, ...] = get_args(Synth)
DIRECTIONS: tuple[Direction, ...] = get_args(Direction)
SAMPLE_RATE = 22050  # Hz. Fixed: the sample rate is not a control.
N_FFT_CHOICES = (256, 512, 1024, 2048, 4096, 8192)

# The URL keys of the settings themselves, which no feature flag may use.
SETTING_KEYS = frozenset(
    {"synth", "chord", "strum", "dir", "detune", "seed", "nfft", "window", "hop"}
)

# Open-position chords as (string, fret) pairs; string 0 is the low E.
PRESETS: dict[str, Positions] = {
    "C major": ((1, 3), (2, 2), (3, 0), (4, 1), (5, 0)),
    "G major": ((0, 3), (1, 2), (2, 0), (3, 0), (4, 0), (5, 3)),
    "A minor": ((1, 0), (2, 2), (3, 2), (4, 1), (5, 0)),
    "E minor": ((0, 0), (1, 2), (2, 2), (3, 0), (4, 0), (5, 0)),
    "D major": ((2, 0), (3, 2), (4, 3), (5, 2)),
    "Single note (A2)": ((1, 0),),
}


@dataclass(frozen=True)
class Settings:
    """Every control of the debugger. `hop=None` means `n_fft // 4`."""

    synth: Synth = "additive"
    positions: Positions = PRESETS["C major"]
    strum_ms: float = 20.0
    direction: Direction = "down"
    detune_cents: tuple[float, ...] = field(default=(0.0,) * NUM_STRINGS)
    seed: int = 0
    n_fft: int = 2048
    hop: int | None = None
    window: WindowName = "hann"
    flags: tuple[tuple[str, str], ...] = ()  # (key, value), sorted; defaults are left out


def format_positions(positions: Positions) -> str:
    """`((1, 3), (2, 2))` to `"1:3,2:2"`."""
    return ",".join(f"{s}:{k}" for s, k in positions)


def parse_positions(text: str) -> Positions:
    """Inverse of `format_positions`; spaces are allowed. Raises ValueError on bad input."""
    pairs: list[tuple[int, int]] = []
    for token in text.replace(" ", "").split(","):
        if not token:
            continue
        string, sep, fret = token.partition(":")
        if not sep:
            raise ValueError(f"expected string:fret, got {token!r}")
        pairs.append((int(string), int(fret)))
    if not pairs:
        raise ValueError("the chord needs at least one string:fret pair")
    return tuple(pairs)


def to_chord_config(settings: Settings) -> ChordConfig:
    """The synth half of the settings. `ChordConfig` validates positions and detune."""
    return ChordConfig(
        positions=settings.positions,
        synth=settings.synth,
        strum_ms=settings.strum_ms,
        direction=settings.direction,
        detune_cents=settings.detune_cents,
    )


def to_stft_config(settings: Settings) -> StftConfig:
    """The STFT half of the settings. `StftConfig` validates `n_fft`, hop and window."""
    return StftConfig(n_fft=settings.n_fft, hop_length=settings.hop, window=settings.window)


# --- URL query string ---


def to_query(settings: Settings) -> str:
    """The settings as a query string (`?synth=...`). `hop` is omitted while it is automatic."""
    params = {
        "synth": settings.synth,
        "chord": format_positions(settings.positions),
        "strum": f"{settings.strum_ms:g}",
        "dir": settings.direction,
        "detune": ",".join(f"{c:g}" for c in settings.detune_cents),
        "seed": str(settings.seed),
        "nfft": str(settings.n_fft),
        "window": settings.window,
    }
    if settings.hop is not None:
        params["hop"] = str(settings.hop)
    params.update(settings.flags)
    return "?" + urlencode(params, safe=",:")


def _query_items(query: str | None) -> dict[str, str]:
    return {k: v[0] for k, v in parse_qs((query or "").lstrip("?")).items()}


def _query_flags(
    raw: dict[str, str], flags: tuple[AnyFlag, ...]
) -> tuple[dict[str, Value], list[str]]:
    """The flag values in the query, and a message for each one that is invalid."""
    values: dict[str, Value] = {}
    errors: list[str] = []
    for flag in flags:
        if flag.key in raw:
            try:
                values[flag.key] = flag.parse(raw[flag.key])
            except ValueError as exc:
                errors.append(str(exc))
    return values, errors


def rejected_flags(query: str | None, flags: tuple[AnyFlag, ...]) -> list[str]:
    """Why each invalid flag of the query was ignored by `from_query`."""
    return _query_flags(_query_items(query), flags)[1]


def from_query(query: str | None, flags: tuple[AnyFlag, ...] = ()) -> Settings:
    """Parse a query string. Missing keys take the defaults; a bad setting raises ValueError.

    `flags` are the declared feature flags. An invalid flag value takes that flag's default, so
    that the rest of a shared URL survives (`rejected_flags` says which). Keys that are neither a
    setting nor a flag are ignored.
    """
    raw = _query_items(query)
    base = Settings()
    synth = raw.get("synth", base.synth)
    direction = raw.get("dir", base.direction)
    window = raw.get("window", base.window)
    if synth not in SYNTHS:
        raise ValueError(f"unknown synth {synth!r}; choose from {SYNTHS}")
    if direction not in DIRECTIONS:
        raise ValueError(f"unknown direction {direction!r}; choose from {DIRECTIONS}")
    if window not in WINDOW_NAMES:
        raise ValueError(f"unknown window {window!r}; choose from {WINDOW_NAMES}")
    detune = (
        tuple(float(c) for c in raw["detune"].split(",")) if "detune" in raw else base.detune_cents
    )
    return Settings(
        synth=cast(Synth, synth),
        positions=parse_positions(raw["chord"]) if "chord" in raw else base.positions,
        strum_ms=float(raw.get("strum", base.strum_ms)),
        direction=cast(Direction, direction),
        detune_cents=detune,
        seed=int(raw.get("seed", base.seed)),
        n_fft=int(raw.get("nfft", base.n_fft)),
        hop=int(raw["hop"]) if "hop" in raw else None,
        window=cast(WindowName, window),
        flags=non_default(flags, _query_flags(raw, flags)[0]),
    )


# --- Controls (what the Dash components hold) ---


def from_controls(
    synth: Synth | None,
    chord: str | None,
    strum_ms: float | None,
    direction: Direction | None,
    detune: tuple[float | None, ...],
    seed: int | None,
    n_fft: int | None,
    hop: int | None,
    window: WindowName | None,
) -> Settings:
    """Component values to settings. A cleared field (None) falls back to its default."""
    d = Settings()
    return Settings(
        synth=synth or d.synth,
        positions=parse_positions(chord) if chord and chord.strip() else d.positions,
        strum_ms=d.strum_ms if strum_ms is None else float(strum_ms),
        direction=direction or d.direction,
        detune_cents=tuple(0.0 if c is None else float(c) for c in detune),
        seed=d.seed if seed is None else int(seed),
        n_fft=n_fft or d.n_fft,
        hop=hop or None,
        window=window or d.window,
    )
