# 00. How to use this repo

## What problem it solves in the project

Before writing the first STFT you need a place where every change checks itself. This repo has rules that do not depend on anyone's memory: the core does not import librosa, the core is typed end to end, there is a single format, and everything reaches `main` through a PR with green CI. This doc explains which tool enforces each rule, why it exists, and what the workflow of each feat looks like.

## Intuition (no formulas)

Think of a laboratory bench. Before you measure anything, you calibrate the instruments and decide what counts as a valid measurement. The tools in this repo are those instruments:

- **uv** guarantees that your machine and CI use exactly the same versions, thanks to `uv.lock`.
- **ruff** handles style and common mistakes, so a code review never argues about commas.
- **pyright** checks types. In the core it is strict: every function declares what it takes and what it returns, which in DSP prevents mixing up an array of samples with an array of bins.
- **import-linter** draws the boundary of the core: `chordp` cannot import librosa, dash or plotly.
- **pytest + hypothesis** test behavior. hypothesis generates hundreds of random signals to look for the case that breaks a property.
- **pre-commit** runs part of this before every commit, so you find out on your machine and not in CI.

## The tools, one by one

### uv: a reproducible environment

`uv sync` creates `.venv/` with what `uv.lock` says. CI uses `uv sync --locked`, which fails if `pyproject.toml` and `uv.lock` disagree, so nobody adds a dependency without updating the lock. Python is pinned in `.python-version` (3.13), and the package declares `>=3.13`.

There are two groups of dependencies:

- **Core runtime:** numpy only.
- **`dev` group:** the tools in this doc. In phase 1, librosa, dash and plotly are added in development groups, never in the core runtime.

### ruff: lint and format

`ruff check` looks for errors (unused imports, odd comparisons, numpy traps via the `NPY` rules). `ruff format` rewrites the code into a single format. The docstring rules (`D`) are off on purpose: long explanations live in these docs, not in mandatory docstrings.

### pyright: strict types in the core

In `src/chordp` it runs in **strict** mode: a parameter without a type, or a value of unknown type, is an error. In `tests/`, `reference/` and `debugger/` it runs in **standard** mode, because the librosa and plotly stubs are incomplete and strict mode there would mean fighting noise.

### import-linter: the core boundary

This project exists so that you implement every algorithm yourself. If `chordp` could import librosa, sooner or later a call to `librosa.cqt` would replace yours without anyone noticing. The `forbidden` contract prevents that mechanically: it analyzes the imports in the source code without running it, so it works even if librosa is not installed.

librosa is still used, but as the **oracle**: the adapters in `reference/` call it with parameters equivalent to yours, and an A/B test compares the two results within a documented tolerance.

Limit: a dynamic import (`importlib.import_module("librosa")`) is not detected by any static analysis. The rule in `AGENTS.md` covers that gap.

### pytest + hypothesis: properties instead of examples

An example test says "for this input, this output". A property test says "for *any* valid input, this holds". The repo's property test says:

$$\left|\mathrm{IFFT}(\mathrm{FFT}(x))_n - x_n\right| \le 10^{-12} \quad \text{for every real signal } x \text{ of 1 to 256 samples in } [-1, 1]$$

It is not an exact equality: in float64 the round trip leaves rounding errors of the order of $10^{-16}$. Experiment 4 shows what happens if you demand equality.

hypothesis generates the signals and, if one fails, shrinks it to the smallest case that still fails (*shrinking*). There are two profiles:

- **`dev`** (default): random, and it stores the failed examples in `.hypothesis/` so they are retried first.
- **`ci`**: deterministic (`derandomize=True`), with no database, so a CI run can be repeated.

### pre-commit and Conventional Commits

`uv run pre-commit install` installs two hooks:

- **`pre-commit`:** runs ruff on the files you are about to commit and fixes them if it can. If it modified them, the commit stops so you can review and add them again.
- **`commit-msg`:** requires messages in the [Conventional Commits](https://www.conventionalcommits.org/) format: `type(optional scope): description`, with `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `chore`, `ci` or `build`.

`fixup!` commits are allowed inside a PR. The merge is a squash: the PR title becomes the only commit on `main`, which is why CI checks it strictly.

### marimo notebooks: interactive and tested

Notebooks are [marimo](https://marimo.io/) notebooks stored as plain `.py` files in a doc's `notebooks/` folder, so they diff, lint and type-check like any other code. Open the tracer notebook (a sine with a frequency slider) with:

```bash
uv run marimo edit docs/learn/00-how-to-use-this-repo/notebooks/sine_slider.py
```

How they are checked:

- **ruff and pyright** cover them like any other file (standard mode outside `src/chordp`).
- **pytest** collects every `docs/learn/*/notebooks/*.py` as a test module. marimo turns each cell named `test_*` into a test, and a test cell runs the cells it depends on. A notebook therefore needs at least one `test_*` cell that uses the result of its computation cells, otherwise a broken cell goes unnoticed.
- Keep a test cell exclusively made of test code: marimo skips cells that mix in other statements.

### CI and the protection of `main`

Every PR runs two checks in GitHub Actions:

- **`checks`:** `uv sync --locked`, ruff, pyright, import-linter and pytest with the `ci` profile.
- **`commits`:** the PR title (strict) and each commit in the PR (tolerant).

The `protect-main` ruleset requires a PR with both checks green, allows only squash merges, and blocks force pushes and deletion of `main`. Nobody has an exception, not even the owner: agents use your `gh` token, so an exception for you would also be one for them.

## The debugger and its feature flags

`uv run python -m debugger` starts the debugger at <http://127.0.0.1:8050>. The **Feature flags** section under the controls holds, for each panel, its on/off switch and the choices of its stage:

- **Show a panel** (`show-<panel>`, `on` by default). A panel that is switched off is hidden and not computed, which keeps the page fast while you work on one view. Switch it on again and it is rendered from the current settings.
- **Pick an implementation.** For example, `stft-clip` chooses the STFT behind the spectrogram: `ours` (default) or `librosa`.
- **Set an option or a number** of a stage, such as a threshold or a kernel size. A number box that starts blank means "automatic". A box outlined in red holds a value out of its range, and the views keep the last valid one.

Each stage lists its flags in its own learning doc: [the STFT's](../04-time-frequency-uncertainty/README.md) and [the phasor helix's](../02-dft-fft-and-phasors/README.md#the-helix-in-the-debugger).

A flag goes into the URL only when it differs from its default, so `?show-helix=off&stft-clip=librosa` opens the debugger without the helix and with librosa's STFT in the spectrogram. Copy the URL to share or reproduce a setup. A flag with a value that does not exist, or a number out of range, takes its default: the rest of the URL still loads and a notice says what was ignored. An invalid setting (`?synth=banjo`) still loads all the defaults.

**Adding a stage** takes new files only: its implementations in `debugger/composition/<stage>.py`, its figure builders in `debugger/figures/<stage>.py` and its panels in `debugger/panels/<stage>.py`. The three packages discover their modules. A panel declares its pickers (`Slot`), choices (`Flag`) and numbers (`NumberFlag`), and the page builds the controls and the URL keys from them. A stage with nothing to compare against leaves its `oracle` out.

## The workflow of a feat

Each phase of the roadmap (`docs/BRIEF.md` §8) is worked like this, with the skills installed in `.agents/skills/`. In Kiro a skill is activated by asking for it by name ("run grill-me on phase 1").

1. **`grill-me`** (or `grill-with-docs`): the agent asks you questions in rounds until no decisions are left open.
2. **`to-spec`**: publishes the phase spec as a parent issue.
3. **`to-tickets`**: splits it into vertical slices ("tracer bullets"), as sub-issues with their dependencies.
4. **`implement`** per ticket, on its branch (`feat/<issue>-<slug>`): red test first (`tdd`), then the code.
5. **Learning doc** in `docs/learn/`, with its reproducible figure.
6. **`code-review`** and a PR with the **`pr`** skill (`Closes #n`).
7. **Your approval** in the conversation. Only then does the agent merge.

## The evaluation bench

From phase 2 on, progress is a number: how many notes an estimator finds on a seeded set of clips. [The evaluation bench](bench.md) says how to run it and how to read its table.

## How to read the learning docs

Each doc is a folder, `docs/learn/NN-slug/`, and its `README.md` is the main page. The main page follows the same template: the problem it solves in the project, intuition without formulas, the math, the physics or computing behind it, how it translates to code (with links to file and line), a reproducible experiment, the comparison with librosa, common mistakes and further reading. Longer deep dives go in subpages next to the `README.md`. Runnable, tested code goes in the folder's `examples/`, and interactive marimo notebooks go in `notebooks/`. Figures live in `docs/figures/NN-slug/`. Read the docs in the order of the [index](../README.md): each one uses what the previous ones explained. The terms are in [`GLOSSARY.md`](../../glossary.md).

To read them as a local website with rendered math, search and live reload, run `uv run zensical serve` and open <http://localhost:8000>. The Markdown stays readable on GitHub without it.

## How it translates to code

| Rule | Where it lives |
|---|---|
| Pinned versions | [`uv.lock`](../../../uv.lock), [`.python-version`](../../../.python-version), dependencies in [`pyproject.toml:10`](../../../pyproject.toml#L10) |
| ruff rules | [`pyproject.toml:35`](../../../pyproject.toml#L35) |
| Strict pyright in the core | [`pyproject.toml:46`](../../../pyproject.toml#L46) |
| Implementations per stage | [`debugger/composition/`](../../../debugger/composition/__init__.py) |
| Feature flags | [`debugger/flags.py`](../../../debugger/flags.py), [`debugger/panels/`](../../../debugger/panels/common.py) |
| Core boundary | [`pyproject.toml:55`](../../../pyproject.toml#L55) |
| hypothesis profiles | [`conftest.py:11`](../../../conftest.py#L11) |
| Local hooks | [`.pre-commit-config.yaml`](../../../.pre-commit-config.yaml) |
| `checks` check | [`.github/workflows/ci.yml`](../../../.github/workflows/ci.yml) |
| `commits` check | [`.github/workflows/commits.yml`](../../../.github/workflows/commits.yml) |
| Protection of `main` | [`.github/rulesets/main.json`](../../../.github/rulesets/main.json) |

## Reproducible experiment

Check that each tool fails when it should. Each step creates a probe file and deletes it at the end.

```bash
uv sync
uv run pre-commit install

# 1. The core boundary: the contract becomes BROKEN.
echo 'import librosa' > src/chordp/_probe.py
uv run lint-imports
rm src/chordp/_probe.py

# 2. Strict types: errors in the core, none in tests/.
printf 'def scale(x, k):\n    return [v * k for v in x]\n' > src/chordp/_probe.py
cp src/chordp/_probe.py tests/_probe.py
uv run pyright src/chordp/_probe.py tests/_probe.py
rm src/chordp/_probe.py tests/_probe.py

# 3. Conventional Commits: the hook rejects the message.
git commit --allow-empty -m "added some stuff"

# 4. hypothesis finds a counterexample when the absolute tolerance is removed.
sed -i.bak 's/atol=1e-12/atol=0/' tests/test_smoke.py
uv run pytest tests/test_smoke.py -q
mv tests/test_smoke.py.bak tests/test_smoke.py
```

What to observe:

1. `chordp is not allowed to import librosa`.
2. Seven errors (`reportMissingParameterType`, `reportUnknownParameterType`, `reportUnknownVariableType`), all in the `src/chordp` file, none in `tests/`.
3. `[Bad commit message] >> added some stuff`.
4. The test fails with a signal like `x=array([1., 0., 1.])` (the exact array varies between runs) and `Max relative difference among violations: inf`. hypothesis shrank it to simple values (*shrinking*). The cause is the sample at `0.`: the FFT round trip returns something of the order of $10^{-16}$ in its place, and against an exact zero any relative error is infinite. That is why numerical tests need an **absolute** tolerance in addition to the relative one. This idea returns in phase 1, when comparing our own STFT against librosa.

## Common mistakes and limits

- **Forgetting `uv run pre-commit install`** in a fresh clone: the hooks do not run and you find out in CI.
- **Installing the hooks from a worktree**: worktrees share `.git/hooks`, and the hook points at the `.venv` of the worktree where you installed it. If you delete that worktree, the hooks stop working in all of them. Install them from the main clone (`~/Developer/ChordP`).
- **Changing `pyproject.toml` without `uv lock`**: CI fails at `uv sync --locked`. Use `uv add` and `uv remove`, which update both files.
- **A hook "fails" because it fixed files**: ruff rewrote them. Review the diff, `git add` and commit again.
- **Merging `main` into the branch**: the commit is accepted, but prefer `git rebase origin/main` for a clean history.
- **The hypothesis `dev` profile is not reproducible**: if a property test fails locally, the example stays in `.hypothesis/` and is retried first on the next run.

## Further reading

- [uv documentation](https://docs.astral.sh/uv/): projects, lockfile and dependency groups.
- [hypothesis documentation](https://hypothesis.readthedocs.io/): strategies, *shrinking* and profiles.
- [import-linter](https://import-linter.readthedocs.io/): contract types.
- [Conventional Commits](https://www.conventionalcommits.org/).
- MacIver, D. R. et al. (2019). "Hypothesis: A new approach to property-based testing". *Journal of Open Source Software*, 4(43), 1891.
