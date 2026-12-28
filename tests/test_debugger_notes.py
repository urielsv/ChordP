"""The note panel: stepping, the comparison with the truth, its flags and the doc figures."""

from typing import Any

import numpy as np
import pytest

from chordp.pitch.notes import NoteConfig, harmonic_summation
from chordp.synth.chord import ChordConfig, plan_notes
from debugger.app import update_panel, values_from_settings
from debugger.composition import StageImplementations, load_registry
from debugger.figures import FIGURES
from debugger.panels import collect_panels
from debugger.panels.notes import NOTES_GRAPH_ID, comparison_text, iteration_text
from debugger.settings import Settings

REGISTRY = load_registry()
PANEL = next(p for p in collect_panels() if p.id == "notes")
A2 = Settings(positions=((1, 0),))


def _render(
    step: int | None = 1,
    settings: Settings = Settings(),  # noqa: B008  (frozen)
    registry: Any = REGISTRY,
    **flags: Any,
) -> tuple[Any, str]:
    controls = {f.key: f.to_control(f.default) for f in PANEL.flags(registry)}
    controls |= {k.replace("_", "-"): v for k, v in flags.items()}
    values = values_from_settings(settings)
    (fig, text), error, _ = update_panel(PANEL, registry, values, controls, (step,))
    assert error == ""
    return fig, text


def _trace(fig: Any, name: str) -> Any:
    return next(t for t in fig.data if name in t.name)


def test_the_note_stage_has_no_oracle() -> None:
    assert REGISTRY["notes"].oracle is None
    assert PANEL.outputs[0][0] == NOTES_GRAPH_ID


def test_stepping_shows_another_note_and_a_smaller_salience() -> None:
    first, _ = _render(1)
    second, text = _render(2)
    a, b = _trace(first, "chosen"), _trace(second, "chosen")
    assert a.x != b.x
    assert np.max(_trace(second, "salience").y) < np.max(_trace(first, "salience").y)
    assert _trace(first, "what is cancelled").y
    assert [line[0] for line in text.splitlines()[1:3]] == [" ", ">"]


def test_a_step_past_the_end_shows_the_last_iteration() -> None:
    fig, text = _render(6, A2)
    assert _trace(fig, "rejected")
    assert "S did not rise" in text
    assert _render(None, A2)[1].splitlines()[1].startswith(">")


def test_the_comparison_names_what_was_found_missed_and_wrong() -> None:
    _, text = _render(1, A2)
    assert "A2   found" in text
    assert "MISSED" not in text
    assert "WRONG" not in text
    _, text = _render(1, Settings(positions=((1, 0),), synth="karplus-strong"), notes_gamma=0.0)
    assert "A3   WRONG, octave of a true note" in text
    assert "WRONG, not played" in text
    _, text = _render(1, notes_gamma=1.0)
    assert "MISSED" in text


def test_the_comparison_uses_the_rules_of_the_bench() -> None:
    """E3 -40 cents is 70 cents from the octave of a true E2 +30, so it is not its octave."""
    truth = plan_notes(ChordConfig(((0, 0),), detune_cents=(30.0,) * 6))
    e3 = 164.814 * 2 ** (-40 / 1200)
    text = comparison_text(truth, [truth[0].f0_hz, e3])
    assert "E3   WRONG, not played" in text
    # Two estimates of one pitch count once, and the closest string gives the cents.
    assert "WRONG" not in comparison_text(truth, [truth[0].f0_hz, truth[0].f0_hz * 1.001])


def test_noise_is_named_as_the_reason_to_stop() -> None:
    freqs = np.arange(1, 4097) * 22_050 / 8192
    noise = np.random.default_rng(0).random(len(freqs))
    assert "noise" in iteration_text(harmonic_summation(noise, freqs, NoteConfig()), 0)


def test_the_flags_reach_the_stage() -> None:
    seen: list[NoteConfig] = []

    def spy(magnitudes: Any, frequencies: Any, config: NoteConfig, /) -> Any:
        seen.append(config)
        assert len(frequencies) == 2049
        return harmonic_summation(magnitudes, frequencies, config)

    registry = {**REGISTRY, "notes": StageImplementations({"harmonic-summation": spy}, "harmonic-summation")}  # fmt: skip  # noqa: E501
    flags = {"tolerance": 25, "harmonics": 12, "compression": 0.7, "cancellation": 1.2}
    flags |= {"gamma": 0.8, "range": 40}
    _render(registry=registry, notes_nfft="4096", **{f"notes_{k}": v for k, v in flags.items()})
    assert seen == [
        NoteConfig(
            tolerance_cents=25.0,
            harmonics=12,
            compression=0.7,
            cancellation=1.2,
            polyphony_exponent=0.8,
            peak_range_db=40.0,
        )
    ]


@pytest.mark.parametrize("name", ["peak-interpolation", "harmonic-summation-steps", "octave-error"])
def test_the_doc_figures_are_registered_and_deterministic(name: str) -> None:
    spec = FIGURES[name]
    assert spec.doc == "11-harmonic-series-and-octave-ambiguity"
    assert spec.builder(1).to_dict() == spec.builder(1).to_dict()


def test_the_octave_error_figure_shows_one() -> None:
    fig = FIGURES["octave-error"].builder(0)
    titles = [a.text for a in fig.layout.annotations]  # pyright: ignore
    assert titles[0] == "additive: played A2, reported A2"
    assert "reported A2, A3" in titles[1]


def test_partial_ladders_mark_the_partials_that_two_notes_share() -> None:
    _, shared, alone = FIGURES["partial-ladders"].builder(0).to_dict()["data"]
    rows = {"E3": 4, "D3": 3, "C#3": 2, "A3": 1, "E4": 0}
    count = {
        name: (list(shared["y"]).count(r), list(alone["y"]).count(r)) for name, r in rows.items()
    }
    assert count == {"E3": (4, 4), "D3": (3, 6), "C#3": (2, 7), "A3": (6, 0), "E4": (4, 0)}


def test_the_figure_by_hand_shows_the_numbers_of_the_chapter() -> None:
    data = FIGURES["two-notes-by-hand"].builder(0).to_dict()["data"]
    heights = [list(t["text"]) for t in data if t["name"] == "height"]
    assert heights == [
        ["24", "18", "12", "17", "6", "6", "4.5"],
        ["0", "18", "6", "11.3", "4.5", "6", "4.5"],
        ["0", "0", "6", "5.67", "4.5", "4", "3.38"],
    ]
