"""Keep the other views on the time range of the waveform and spectrogram.

`time-range` (a `dcc.Store`) holds what the waveform and spectrogram show, as
`[start_s, stop_s]`. Every graph a `Panel` lists in `graphs_3d` or `graphs_2d` follows it. The
contract for a 3D view is that its scene's `xaxis` is time, in seconds. For a 2D view it is that
the figure has one x axis, `xaxis`, in seconds: stack its rows on y-axis domains, not subplots.

To add a view: list its `dcc.Graph` id in the `graphs_3d` or `graphs_2d` of its `Panel`, and
build its figure with time on that axis. The callback in `debugger.app` does the rest.
"""

from collections.abc import Sequence

from dash import Patch

SCENE_X = ("scene", "xaxis")  # the time axis of a 3D view
PLOT_X = ("xaxis",)  # the time axis of a 2D view


def time_range_patch(time_range: Sequence[float] | None, axis: Sequence[str] = SCENE_X) -> Patch:
    """A `Patch` that sets the time `axis` of the layout to `time_range`, or back to autorange.

    `None` is the reset case (no range known). The app's store holds `[0, duration]` after a
    double-click reset, so it shows the whole clip without passing `None`.
    The patch changes only the axis range, so the camera and the traces stay as they are.
    """
    patch = Patch()
    target = patch["layout"]
    for key in axis:
        target = target[key]
    if time_range is None:
        target["range"] = None
        target["autorange"] = True
    else:
        t0, t1 = time_range
        target["range"] = [t0, t1]
        target["autorange"] = False
    return patch
