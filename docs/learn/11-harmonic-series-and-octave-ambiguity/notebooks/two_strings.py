import marimo

__generated_with = "0.26.1"
app = marimo.App()

with app.setup:
    import sys
    from pathlib import Path

    import marimo as mo
    import numpy as np

    sys.path.insert(0, str(Path(__file__).parent.parent / "examples"))
    from two_notes import (  # pyright: ignore[reportMissingImports]
        cancel,
        find_notes,
        salience,
        string,
        together,
    )

    SR = 44100
    NAMES = {55: "A1", 110: "A2", 165: "E3", 220: "A3", 330: "E4", 440: "A4"}


@app.cell
def _():
    second = mo.ui.dropdown({"E3": 165, "A3": 220, "E4": 330}, value="E3", label="Second string")
    height = mo.ui.slider(start=0, stop=60, step=1, value=18, label="Its height (A2 has 24)")
    gamma = mo.ui.slider(start=0.0, stop=1.0, step=0.01, value=0.67, label="gamma")
    mo.output.replace(mo.vstack([second, height, gamma]))
    return gamma, height, second


@app.cell
def _(gamma, height, second):
    peaks = together(string(110, 24), string(second.value, height.value))
    found = find_notes(peaks, list(NAMES), gamma.value)
    # Two rounds, with the numbers that decide.
    first = found[0]
    left = cancel(peaks, first)
    next_best = max((f for f in NAMES if f != first), key=lambda f: salience(left, f))
    ratio = salience(left, next_best) / salience(peaks, first)
    return first, found, left, next_best, peaks, ratio


@app.cell
def _(first, found, gamma, height, left, next_best, peaks, ratio, second):
    t = np.arange(2 * SR) / SR
    tones = [a * np.sin(2 * np.pi * f * t) for f, a in peaks.items()]
    y = np.sum(tones, axis=0) * np.exp(-2 * t)
    y *= np.minimum(1, t / 0.01) * np.minimum(1, (t[-1] - t) / 0.05)  # no clicks at the ends
    rows = [
        {"candidate": name, "round 1": salience(peaks, f), "round 2": salience(left, f)}
        for f, name in NAMES.items()
    ]
    mo.vstack(
        [
            mo.md(f"**Played:** A2 and {NAMES[second.value]} with height {height.value}"),
            mo.md("**Found:** " + ", ".join(NAMES[f] for f in found)),
            mo.ui.table(rows, selection=None),
            mo.md(
                f"The second note, {NAMES[next_best]}, has {ratio:.2f} times the salience of the "
                f"first, {NAMES[first]}. It needs more than {2**gamma.value - 1:.2f}."
            ),
            mo.audio(0.5 * y / np.max(np.abs(y)), rate=SR, normalize=False),
        ]
    )
    return


@app.cell
def test_the_ratio_decides_the_second_note(found, gamma, ratio):
    assert (len(found) >= 2) == (ratio > 2**gamma.value - 1)


if __name__ == "__main__":
    app.run()
