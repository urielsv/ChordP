"""The note stage's panel: steps through the iterations and compares the notes with the truth."""

from collections.abc import Sequence
from typing import Any

from dash import dcc, html

from chordp.dsp.stft import StftConfig
from chordp.pitch.notes import NoteConfig, NoteEstimate
from chordp.synth.chord import NoteTruth, plan_notes
from chordp.synth.strings import cents_between
from debugger.figures.notes import (
    NOTE_N_FFT,
    iteration_figure,
    note_label,
    note_name,
    segment_spectrum,
)
from debugger.flags import Flag, NumberFlag
from debugger.panels.common import Context, Panel, Slot, clip
from debugger.settings import SAMPLE_RATE, Settings, to_chord_config

NOTES_GRAPH_ID = "notes-graph"
MATCH_CENTS = 50.0  # the bench's default tolerance
DEFAULTS = NoteConfig()


def to_note_config(context: Context) -> NoteConfig:
    """The panel's flags as the stage's config."""

    def number(key: str) -> float:
        value = context.number(key)
        assert value is not None  # every flag of this panel has a default
        return value

    return NoteConfig(
        tolerance_cents=number("notes-tolerance"),
        harmonics=int(number("notes-harmonics")),
        compression=number("notes-compression"),
        cancellation=number("notes-cancellation"),
        polyphony_exponent=number("notes-gamma"),
        peak_range_db=number("notes-range"),
    )


def comparison_text(truth: Sequence[NoteTruth], found: Sequence[float]) -> str:
    """A line per true pitch and per wrong note. Cents are from the string's true frequency."""
    strings: dict[int, list[float]] = {}
    for note in truth:
        strings.setdefault(note.midi, []).append(note.f0_hz)
    left = list(found)
    lines: list[str] = []
    for midi, f0s in sorted(strings.items()):
        errors = {f: min((cents_between(f, f0) for f0 in f0s), key=abs) for f in left}
        best = min(errors, key=lambda f: abs(errors[f]), default=None)
        if best is not None and abs(errors[best]) <= MATCH_CENTS:
            left.remove(best)
            lines.append(f"  {note_name(midi):<4} found, {errors[best]:+.1f} cents off")
        else:
            lines.append(f"  {note_name(midi):<4} MISSED")
    for f in sorted(left):
        name = note_label(f).split()[0]
        octave = any(
            name.rstrip("0123456789") == note_name(m).rstrip("0123456789") for m in strings
        )
        lines.append(f"  {name:<4} WRONG, {'octave of a true note' if octave else 'not played'}")
    return "\n".join(["true notes against the notes found:", *lines])


def iteration_text(estimate: NoteEstimate, step: int) -> str:
    """A line per iteration, the shown one marked, and why the search stopped."""
    lines = ["     note       salience  score S"]
    for i, it in enumerate(estimate.iterations):
        mark = ">" if i == step else " "
        end = "" if it.accepted else "   S did not rise: stop, not a note"
        label = f"{note_label(it.f0_hz)} c"
        lines.append(f"{mark} {i + 1}  {label:<10} {it.peak_salience:>8.2f} {it.score:>8.2f}{end}")
    if estimate.iterations[-1].accepted:
        lines.append("  stopped at the maximum number of notes or with no candidate left")
    return "\n".join(lines)


def render_notes(settings: Settings, context: Context) -> tuple[Any, ...]:
    config = StftConfig(
        n_fft=int(context.choice("notes-nfft")), window=settings.window, center=False
    )
    stft_impl = context.implementation("notes-stft")
    spectrum = segment_spectrum(clip(settings), SAMPLE_RATE, stft_impl, config)
    estimate: NoteEstimate = context.implementation("notes-impl")(
        *spectrum, to_note_config(context)
    )
    truth = plan_notes(to_chord_config(settings))
    wanted = int(context.inputs[0] or 1)
    step = max(0, min(wanted, len(estimate.iterations)) - 1)
    fig = iteration_figure(estimate, truth, step)
    text = f"{iteration_text(estimate, step)}\n\n{comparison_text(truth, estimate.frequencies)}"
    return fig, text


def _body() -> list[Any]:
    return [
        html.H3("Notes: harmonic summation, one iteration at a time"),
        html.Label("Iteration (a number past the last one shows the last)"),
        dcc.Slider(
            1,
            DEFAULTS.max_notes,
            1,
            value=1,
            id="notes-step",
            marks={i: str(i) for i in range(1, DEFAULTS.max_notes + 1)},
        ),
        html.Pre(id="notes-readout"),
        dcc.Graph(id=NOTES_GRAPH_ID, config={"displaylogo": False}),
    ]


PANELS = (
    Panel(
        id="notes",
        title="notes",
        order=800,
        body=_body,
        outputs=((NOTES_GRAPH_ID, "figure"), ("notes-readout", "children")),
        render=render_notes,
        inputs=(("notes-step", "value"),),
        slots=(
            Slot("notes-impl", "Note estimator", "notes"),
            Slot("notes-stft", "Notes: STFT", "stft"),
        ),
        options=(
            Flag("notes-nfft", "Notes: n_fft", ("2048", "4096", "8192", "16384"), str(NOTE_N_FFT)),
            NumberFlag(
                "notes-tolerance", "Notes: tolerance, cents", 5, 50, 5, DEFAULTS.tolerance_cents
            ),
            NumberFlag(
                "notes-harmonics", "Notes: partials", 1, 40, 1, DEFAULTS.harmonics, integer=True
            ),
            NumberFlag(
                "notes-compression", "Notes: compression", 0.1, 1.0, 0.1, DEFAULTS.compression
            ),
            NumberFlag(
                "notes-cancellation", "Notes: cancellation d", 0.0, 3.0, 0.1, DEFAULTS.cancellation
            ),
            NumberFlag(
                "notes-gamma", "Notes: stop exponent", 0.0, 1.0, 0.05, DEFAULTS.polyphony_exponent
            ),
            NumberFlag("notes-range", "Notes: peak range, dB", 10, 90, 5, DEFAULTS.peak_range_db),
        ),
    ),
)
