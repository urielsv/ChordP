# AGENTS.md

ChordP is a learning project: the owner builds a guitar voicing detector to learn DSP, MIR and guitar physics. Learning comes first, the working detector second. `docs/BRIEF.md` holds the initial decisions. Read it before starting a phase (§8 roadmap), a feat in a new area (§2 pipeline, §2.1 tuning model, §3 stack) or a learning doc (§5).

## Rules

- **Own core.** Every DSP and inference step in `chordp` is our own implementation on top of numpy (`numpy.fft` and numpy linear algebra are allowed primitives). scipy only for isolated primitives (optimization, `scipy.special`), justified in the PR. Clarity beats speed: an optimized variant lives beside the plain reference version, with a test comparing them.
- **librosa is the oracle.** It lives in `reference/` and the dev dependency group, and is used only for A/B equivalence tests with a documented tolerance. import-linter enforces that `chordp` never imports `librosa`, `dash` or `plotly`.
- **Stages are Protocols.** Each pipeline stage is a `typing.Protocol` in `chordp`, and the core never picks an implementation: tests and the debugger inject one (our own, or the librosa adapter in `reference/`). See [ADR 0002](docs/adr/0002-stages-are-protocols-injected-by-the-caller.md).
- **Learning doc per feat.** `docs/learn/` is a book that teaches from zero. Read [`docs/writing-guide.md`](docs/writing-guide.md) before writing or reviewing a chapter: it holds the reader, the template, the voice, the reference rules and the cold-reader review. Every feat ships a chapter folder `docs/learn/NN-slug/` and links it from the table of contents in `docs/learn/README.md`. Its `README.md` is the main page, with a reproducible, seeded figure command. Optional subpages sit next to it, `examples/` holds runnable code covered by tests, `notebooks/` holds marimo notebooks, and figures go in `docs/figures/NN-slug/`. When a design choice has teaching value (which window, which divergence), the doc explains the alternatives.
- **Language.** Everything is in English: code, docs (`docs/learn/`, `docs/BRIEF.md`), commits, PRs, issues, ADRs, README, GLOSSARY.md.
- **Ask the owner first** before adding a dependency or installing a community skill; give the link and the reason.
- **Data stays out of git.** Audio and datasets (GuitarSet) are downloaded by scripts into gitignored paths.

## Workflow

A phase starts only after the previous one is closed: `grill-me` with the owner, then `to-spec` (parent issue) and `to-tickets` (sub-issues with blocking edges). Use `triage` to move issues through the labels; work only on tickets labelled `ready-for-agent` whose blockers are closed.

One issue per ticket, one branch per ticket, one PR per branch.

1. Branch from `main`: `feat/<issue>-<slug>`, `fix/...`, `docs/...`, `chore/...`, `ci/...`.
2. Implement with the `implement` skill (red test first, via `tdd`).
3. Review with the `code-review` skill; commit fixes on top. `fixup!` commits are fine inside a PR.
4. Open the PR with the `pr` skill, `Closes #<issue>` in the body.
5. Merge only after the owner approves in the conversation: `gh pr merge <n> --squash --auto`. Once `gh pr view <n> --json state` reports `MERGED`, update the owner's local `main` with `git pull --ff-only` in `~/Developer/ChordP` (owner's request).

Commits and PR titles follow Conventional Commits: `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `chore`, `ci`, `build`, optional scope (`feat(dsp): own STFT with Hann window`). The PR title becomes the squash commit on `main`, so CI checks it strictly.

## Commands

```bash
uv sync                       # install from uv.lock
uv run pre-commit install     # once per clone: ruff + commit-msg hooks
uv run pytest                 # HYPOTHESIS_PROFILE=ci for the deterministic CI profile
uv run ruff check
uv run ruff format --check
uv run pyright
uv run lint-imports
uv run python -m debugger     # Phase 1; fails until the debugger exists
uv run python -m debugger.stack  # debugger + docs on 127.0.0.1, restarted if they exit (--port, --docs-port)
uv run marimo edit <notebook>  # open a notebook from a docs/learn/NN-slug/notebooks/ folder
uv run zensical serve         # docs site with math, search and live reload (http://localhost:8000)
uv run zensical build --strict  # what CI runs; fails on broken links or config
uv run python scripts/check_links.py [paths]  # external links of the book; by hand, needs the network
```

## Definition of Done (per feat)

- Tests green locally and in CI, including A/B tests against librosa where an equivalent exists.
- Chapter in `docs/learn/` that follows [`docs/writing-guide.md`](docs/writing-guide.md), including its checklist and a passed cold-reader review, linked from the table of contents.
- New terms added to `GLOSSARY.md`.
- PR references its issue and is approved by the owner.

## Agent skills

### Issue tracker

Issues live in GitHub Issues for `urielsv/ChordP`, managed with the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

The five default labels: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Feedback inbox

Notes written in the debugger wait in `feedback/inbox.jsonl` until an agent files them as issues. See `docs/agents/feedback.md`.

### Domain docs

Single-context: `GLOSSARY.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.
