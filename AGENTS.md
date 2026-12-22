# AGENTS.md

ChordP is a learning project: the owner builds a guitar voicing detector to learn DSP, MIR and guitar physics. Learning comes first, the working detector second. `docs/BRIEF.md` (Spanish) holds the initial decisions and the roadmap; read the sections that touch your task before starting it.

## Rules

- **Own core.** Every DSP and inference step in `chordp` is our own implementation on top of numpy (`numpy.fft` and numpy linear algebra are allowed primitives). scipy only for isolated primitives (optimization, `scipy.special`), justified in the PR. Clarity beats speed: an optimized variant lives beside the plain reference version, with a test comparing them.
- **librosa is the oracle.** It lives in `reference/` and the dev dependency group, and is used only for A/B equivalence tests with a documented tolerance. import-linter enforces that `chordp` never imports `librosa`, `dash` or `plotly`.
- **Learning doc per feat.** Every feat ships a doc in `docs/learn/NN-slug.md` (Spanish, template in `docs/BRIEF.md` §5) with a reproducible, seeded figure command, and updates the index in `docs/learn/README.md`. When a design choice has teaching value (which window, which divergence), the doc explains the alternatives.
- **Language.** `docs/learn/` and `docs/BRIEF.md` are in Spanish. Everything else (code, identifiers, commits, PRs, issues, ADRs, README, GLOSSARY.md) is in English.
- **Ask the owner first** before adding a dependency or installing a community skill; give the link and the reason.
- **Data stays out of git.** Audio and datasets (GuitarSet) are downloaded by scripts into gitignored paths.

## Workflow

One issue per ticket, one branch per ticket, one PR per branch.

1. Branch from `main`: `feat/<issue>-<slug>`, `fix/...`, `docs/...`, `chore/...`, `ci/...`.
2. Implement with the `implement` skill (red test first, via `tdd`).
3. Review with the `code-review` skill; commit fixes on top. `fixup!` commits are fine inside a PR.
4. Open the PR with the `pr` skill, `Closes #<issue>` in the body.
5. Merge only after the owner approves in the conversation: `gh pr merge <n> --squash --auto`. Then update the owner's local `main` (`git pull --ff-only` in `~/Developer/ChordP`).

Commits and PR titles follow Conventional Commits: `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `chore`, `ci`, `build`, optional scope (`feat(dsp): own STFT with Hann window`). The PR title becomes the squash commit on `main`, so CI checks it strictly. `main` is protected by the `protect-main` ruleset (`.github/rulesets/`): every change goes through a PR with `checks` and `commits` green.

## Commands

```bash
uv sync                       # install from uv.lock
uv run pre-commit install     # once per clone: ruff + commit-msg hooks
uv run pytest                 # HYPOTHESIS_PROFILE=ci for the deterministic CI profile
uv run ruff check
uv run ruff format --check
uv run pyright
uv run lint-imports
uv run python -m debugger     # from Phase 1
```

## Definition of Done (per feat)

- Tests green locally and in CI, including A/B tests against librosa where an equivalent exists.
- Learning doc in `docs/learn/` with its reproducible figure, linked from the index.
- New terms added to `GLOSSARY.md`.
- PR references its issue and is approved by the owner.

## Agent skills

### Issue tracker

Issues live in GitHub Issues for `urielsv/ChordP`, managed with the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

The five default labels: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` and `docs/adr/` at the repo root. Learning docs live in `docs/learn/`. See `docs/agents/domain.md`.
