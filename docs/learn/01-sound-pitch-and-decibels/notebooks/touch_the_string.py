import marimo

__generated_with = "0.26.1"
app = marimo.App()

with app.setup:
    import marimo as mo
    import numpy as np

    SR = 44100  # samples per second
    LOW_E = 440 * 2 ** (-29 / 12)
    # A finger over a fret leaves only the partials that have a node there.
    KEEPS = {"no finger": 1, "fret 12": 2, "fret 7": 3, "fret 5": 4}


@app.cell
def _():
    finger = mo.ui.dropdown(list(KEEPS), value="no finger", label="Finger resting over")
    count = mo.ui.slider(start=1, stop=20, step=1, value=12, label="Partials of the string")
    first = mo.ui.checkbox(value=False, label="Remove the lowest partial that sounds")
    mo.output.replace(mo.vstack([finger, count, first]))
    return count, finger, first


@app.cell
def _(count, finger, first):
    step = KEEPS[finger.value]
    partials = [n for n in range(1, count.value + 1) if n % step == 0][first.value :]
    t = np.arange(2 * SR) / SR
    steady = sum((np.sin(2 * np.pi * n * LOW_E * t) / n for n in partials), np.zeros(t.size))
    return partials, steady, step, t


@app.cell
def _(partials, steady, t):
    # Three periods of the low E as a plain SVG polyline: notebooks have no plotting dependency.
    shown = steady[: round(3 * SR / LOW_E)]
    size = max(1e-9, float(np.max(np.abs(steady))))
    width = 600 / shown.size
    fade = np.minimum(1, (t[-1] - t) / 0.05)  # no click at the end
    points = " ".join(f"{width * i:.1f},{70 - 60 * y / size:.1f}" for i, y in enumerate(shown))
    mo.vstack(
        [
            mo.Html(
                '<svg viewBox="0 0 600 140" width="600">'
                '<line x1="0" y1="70" x2="600" y2="70" stroke="lightgray"/>'
                f'<polyline points="{points}" fill="none" stroke="steelblue" />'
                "</svg>"
            ),
            mo.md(
                "Partials that sound: "
                + (", ".join(f"{n} ({n * LOW_E:.0f} Hz)" for n in partials) or "none")
            ),
            mo.audio(0.5 * steady * np.exp(-2 * t) * fade / size, rate=SR, normalize=False),
        ]
    )
    return


@app.cell
def test_the_wave_repeats_with_the_period_of_its_partials(partials, steady, step, t):
    # Holds with or without the lowest partial, as long as two neighbours are left.
    if len(partials) > 1:
        later = np.interp(t[:2000] + 1 / (step * LOW_E), t, steady)
        assert np.allclose(later, steady[:2000], atol=0.05)


if __name__ == "__main__":
    app.run()
