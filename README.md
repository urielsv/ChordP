# ChordP

A guitar voicing detector built from scratch as a learning project in digital signal processing (DSP), music information retrieval (MIR) and guitar physics.

From a clean DI guitar recording it aims to detect the exact notes (with octave and cents), the chord name with inversion, and the three most likely fingerings on the fretboard. A local web debugger shows every stage of the pipeline.

The core DSP is implemented by hand on top of numpy. librosa is used only as a reference to compare against.

## Install

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
```

## Docs

- [`docs/BRIEF.md`](docs/BRIEF.md): project brief and initial decisions.
- [`docs/learn/`](docs/learn/): the book: learn DSP from zero, up to a working detector.
- [`docs/writing-guide.md`](docs/writing-guide.md): how its chapters are written and reviewed.
- [`AGENTS.md`](AGENTS.md): rules for coding agents.

## License

[MIT](LICENSE)
