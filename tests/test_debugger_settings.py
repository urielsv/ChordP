"""Debugger settings: controls to configs, and the URL query string round trip."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from chordp.dsp.stft import StftConfig
from chordp.synth.chord import ChordConfig
from debugger.settings import (
    PRESETS,
    Settings,
    format_positions,
    from_controls,
    from_query,
    parse_positions,
    to_chord_config,
    to_query,
    to_stft_config,
)


def test_settings_map_onto_the_chord_and_stft_configs() -> None:
    s = Settings(
        synth="karplus-strong",
        positions=((0, 3), (1, 2)),
        strum_ms=35.0,
        direction="up",
        detune_cents=(0.0, 0.0, 0.0, 0.0, 12.0, 0.0),
        n_fft=1024,
        hop=100,
        window="blackman",
    )
    assert to_chord_config(s) == ChordConfig(
        positions=((0, 3), (1, 2)),
        synth="karplus-strong",
        strum_ms=35.0,
        direction="up",
        detune_cents=(0.0, 0.0, 0.0, 0.0, 12.0, 0.0),
    )
    assert to_stft_config(s) == StftConfig(n_fft=1024, hop_length=100, window="blackman")


def test_blank_hop_means_a_quarter_of_n_fft() -> None:
    assert to_stft_config(Settings(n_fft=1024, hop=None)).hop == 256


def test_controls_to_settings_with_cleared_fields_use_defaults() -> None:
    s = from_controls(None, "", None, None, (None,) * 6, None, None, None, None)
    assert s == Settings()


def test_controls_to_settings() -> None:
    s = from_controls(
        "karplus-strong", "0:3, 2:0", 10, "up", (0, 1, 2, 3, 4, 5), 7, 512, 64, "hamming"
    )
    assert s == Settings(
        synth="karplus-strong",
        positions=((0, 3), (2, 0)),
        strum_ms=10.0,
        direction="up",
        detune_cents=(0.0, 1.0, 2.0, 3.0, 4.0, 5.0),
        seed=7,
        n_fft=512,
        hop=64,
        window="hamming",
    )


@pytest.mark.parametrize("text", ["", "3", "a:b", "1:2,x"])
def test_bad_chord_text_raises(text: str) -> None:
    with pytest.raises(ValueError, match=r"\w"):
        parse_positions(text)


def test_presets_are_valid_clips() -> None:
    for positions in PRESETS.values():
        assert parse_positions(format_positions(positions)) == positions
        to_chord_config(Settings(positions=positions))  # constructs without error


def test_query_of_the_defaults_round_trips() -> None:
    assert from_query(to_query(Settings())) == Settings()


def test_query_mirrors_every_setting() -> None:
    query = to_query(Settings(hop=128))
    for key in ("synth", "chord", "strum", "dir", "detune", "seed", "nfft", "hop", "window"):
        assert f"{key}=" in query


def test_an_empty_query_gives_the_defaults() -> None:
    assert from_query("") == Settings()
    assert from_query(None) == Settings()


@pytest.mark.parametrize("query", ["?synth=banjo", "?dir=left", "?window=kaiser", "?seed=x"])
def test_bad_query_raises(query: str) -> None:
    with pytest.raises(ValueError, match=r"\w"):
        from_query(query)


@given(
    synth=st.sampled_from(["additive", "karplus-strong"]),
    strings=st.lists(st.integers(0, 5), min_size=1, max_size=6, unique=True),
    fret=st.integers(0, 24),
    strum=st.floats(0, 200, allow_nan=False),
    direction=st.sampled_from(["down", "up"]),
    detune=st.lists(st.floats(-50, 50, allow_nan=False), min_size=6, max_size=6),
    seed=st.integers(0, 10**6),
    n_fft=st.sampled_from([256, 512, 1000, 2048]),
    hop=st.none() | st.integers(1, 2048),
    window=st.sampled_from(["rectangular", "hann", "hamming", "blackman"]),
)
def test_query_round_trip(
    synth: str,
    strings: list[int],
    fret: int,
    strum: float,
    direction: str,
    detune: list[float],
    seed: int,
    n_fft: int,
    hop: int | None,
    window: str,
) -> None:
    s = Settings(
        synth=synth,  # pyright: ignore[reportArgumentType]
        positions=tuple((string, fret) for string in strings),
        strum_ms=float(f"{strum:g}"),
        direction=direction,  # pyright: ignore[reportArgumentType]
        detune_cents=tuple(float(f"{c:g}") for c in detune),
        seed=seed,
        n_fft=n_fft,
        hop=hop,
        window=window,  # pyright: ignore[reportArgumentType]
    )
    assert from_query(to_query(s)) == s
