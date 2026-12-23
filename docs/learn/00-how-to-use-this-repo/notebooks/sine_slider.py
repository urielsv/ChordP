import marimo

__generated_with = "0.26.1"
app = marimo.App()

with app.setup:
    import marimo as mo
    import numpy as np

    SAMPLE_RATE = 8000
    DURATION = 0.02


@app.cell
def _():
    freq = mo.ui.slider(start=50, stop=1000, step=10, value=220, label="Frequency (Hz)")
    mo.output.replace(freq)
    return (freq,)


@app.cell
def _(freq):
    t = np.arange(int(SAMPLE_RATE * DURATION)) / SAMPLE_RATE
    x = np.sin(2 * np.pi * freq.value * t)
    return t, x


@app.cell
def _(t, x):
    # No plotting dependency yet: draw the waveform as a plain SVG polyline.
    points = " ".join(
        f"{300 * ti / t[-1]:.1f},{60 - 50 * xi:.1f}" for ti, xi in zip(t, x, strict=True)
    )
    mo.Html(
        f'<svg viewBox="0 0 300 120" width="600"><polyline points="{points}" '
        'fill="none" stroke="steelblue" stroke-width="1.5"/></svg>'
    )
    return


@app.cell
def test_sine_peaks_at_slider_frequency(freq, x):
    spectrum = np.abs(np.fft.rfft(x))
    bins = np.fft.rfftfreq(len(x), 1 / SAMPLE_RATE)
    assert abs(bins[np.argmax(spectrum)] - freq.value) <= SAMPLE_RATE / len(x)


if __name__ == "__main__":
    app.run()
