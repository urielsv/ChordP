"""Keep the 3D views on the time range of the 2D views.

The 2D views share one time axis, and `time-range` (a `dcc.Store`) holds what it shows as
`[start_s, stop_s]`. Every 3D graph listed in `SYNCED_3D_GRAPHS` follows it. The contract for a
3D view is that its scene's `xaxis` is time, in seconds.

To add a 3D view: give its `dcc.Graph` an id, put the id in `SYNCED_3D_GRAPHS`, and build its
figure with time on the scene's x axis. The callback in `debugger.app` does the rest.
"""

from collections.abc import Sequence

from dash import Patch

WATERFALL_GRAPH_ID = "waterfall-graph"
HELIX_GRAPH_ID = "helix-graph"

# One id per 3D `dcc.Graph` that follows the time range.
SYNCED_3D_GRAPHS: list[str] = [
    WATERFALL_GRAPH_ID,
    HELIX_GRAPH_ID,
]


def time_range_patch(time_range: Sequence[float] | None) -> Patch:
    """A `Patch` that sets the 3D scene's time axis to `time_range`, or back to autorange.

    `None` is the reset case (no range known). The app's store holds `[0, duration]` after a
    double-click reset, so it shows the whole clip without passing `None`.
    The patch changes only the axis range, so the camera and the traces stay as they are.
    """
    patch = Patch()
    axis = patch["layout"]["scene"]["xaxis"]
    if time_range is None:
        axis["range"] = None
        axis["autorange"] = True
    else:
        t0, t1 = time_range
        axis["range"] = [t0, t1]
        axis["autorange"] = False
    return patch
