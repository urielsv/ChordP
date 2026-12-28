import marimo

__generated_with = "0.26.1"
app = marimo.App()

with app.setup:
    import marimo as mo
    import numpy as np


@app.cell
def _():
    samples = mo.ui.slider(start=2, stop=40, step=1, value=8, label="Samples N")
    turns = mo.ui.slider(start=0, stop=16, step=0.5, value=1, label="Turns in total")
    mo.output.replace(mo.vstack([samples, turns]))
    return samples, turns


@app.cell
def _(samples, turns):
    n = np.arange(samples.value)
    points = np.exp(2j * np.pi * turns.value * n / samples.value)
    average = points.mean()
    return average, points


@app.cell
def _(average, points):
    # Plain SVG, 100 px per unit, origin at (150, 150): notebooks have no plotting dependency.
    def xy(z: complex) -> tuple[str, str]:
        return f"{150 + 100 * z.real:.1f}", f"{150 - 100 * z.imag:.1f}"

    path = " ".join(",".join(xy(z)) for z in points)
    dots = "".join(
        '<circle cx="{}" cy="{}" r="5" fill="steelblue"/>'.format(*xy(z)) for z in points
    )
    red = '<circle cx="{}" cy="{}" r="6" fill="crimson"/>'.format(*xy(average))
    mo.vstack(
        [
            mo.Html(
                '<svg viewBox="0 0 300 300" width="420">'
                '<circle cx="150" cy="150" r="100" fill="none" stroke="lightgray"/>'
                f'<polyline points="{path}" fill="none" stroke="lightsteelblue"/>{dots}{red}</svg>'
            ),
            mo.md(f"Length of the average: **{abs(average):.3f}**"),
        ]
    )
    return


@app.cell
def test_whole_turns_average_to_zero_unless_every_step_is_a_full_turn(average, samples, turns):
    if turns.value % samples.value == 0:
        assert abs(average - 1) < 1e-12
    elif turns.value % 1 == 0:
        assert abs(average) < 1e-12


if __name__ == "__main__":
    app.run()
