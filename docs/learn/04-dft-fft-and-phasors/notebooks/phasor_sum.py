import marimo

__generated_with = "0.26.1"
app = marimo.App()

with app.setup:
    import marimo as mo
    import numpy as np

    SAMPLE_RATE = 64  # one second of signal is 64 samples, so probe frequency k is DFT bin k
    TONES = {3: 1.0, 7: 0.5}  # frequency (Hz) -> amplitude of the signal under test


@app.cell
def _():
    freq = mo.ui.slider(start=0, stop=31, step=1, value=3, label="Probe frequency (Hz)")
    mo.output.replace(freq)
    return (freq,)


@app.cell
def _():
    n = np.arange(SAMPLE_RATE)
    x = sum(a * np.cos(2 * np.pi * f * n / SAMPLE_RATE) for f, a in TONES.items())
    return n, x


@app.cell
def _(freq, n, x):
    # The signal times the phasor that turns `freq` times per second, backwards.
    points = x * np.exp(-2j * np.pi * freq.value * n / SAMPLE_RATE)
    # Its mean is the center of mass, which is the DFT bin divided by N.
    center = points.mean()
    return center, points


@app.cell
def _(center, freq, points):
    # No plotting dependency in notebooks: plain SVG, 100 px per unit, origin at (150, 150).
    def xy(z: complex) -> str:
        return f"{150 + 100 * z.real:.1f},{150 - 100 * z.imag:.1f}"

    path = " ".join(xy(z) for z in points)
    cx, cy = xy(center).split(",")
    mo.vstack(
        [
            mo.Html(
                '<svg viewBox="0 0 300 300" width="450">'
                '<line x1="0" y1="150" x2="300" y2="150" stroke="lightgray"/>'
                '<line x1="150" y1="0" x2="150" y2="300" stroke="lightgray"/>'
                f'<polyline points="{path}" fill="none" stroke="steelblue" stroke-width="1"/>'
                f'<circle cx="{cx}" cy="{cy}" r="5" fill="crimson"/></svg>'
            ),
            mo.md(
                f"Probe **{freq.value} Hz**: center of mass at "
                f"{center.real:+.3f} {center.imag:+.3f}i, length **{abs(center):.3f}**."
            ),
        ]
    )
    return


@app.cell
def test_center_of_mass_is_the_dft_bin_over_n(center, freq, x):
    assert abs(center - np.fft.fft(x)[freq.value] / SAMPLE_RATE) < 1e-12


@app.cell
def test_center_leaves_the_origin_only_on_a_tone(center, freq):
    # A real cosine of amplitude a splits into two phasors of length a / 2.
    expected = TONES.get(freq.value, 0.0) / 2
    assert abs(abs(center) - expected) < 1e-12


if __name__ == "__main__":
    app.run()
