# Each pipeline stage is a Protocol, and the caller injects the implementation

Every pipeline stage (STFT first, then CQT, onsets and the rest) is a `typing.Protocol` defined in `chordp`. The core never chooses an implementation: tests and the debugger pass one in. Our implementation lives in `chordp`; the librosa adapter that satisfies the same Protocol lives in `reference/`. We did this so that one parametrized A/B test compares any two implementations, so that adding an implementation adds a comparison for free, and so that the debugger can swap ours for the oracle without the core knowing about librosa. The cost is a config object and a Protocol per stage.

## Considered Options

- **The core calls its own function directly, tests import librosa on the side**: rejected because swapping an implementation in the debugger or in a downstream stage would need patching, and the A/B test would be written once per stage with no shared shape.
- **A registry or factory in the core that picks an implementation by name**: rejected because the core would have to know the oracle exists, which import-linter forbids (`chordp` never imports `librosa`).

## Consequences

- A stage takes its settings as one frozen config dataclass, so every implementation receives exactly the same input.
- A stage's A/B test lists implementations in one dict and runs the same assertions over them.
