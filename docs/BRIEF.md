# Brief for the agent: guitar voicing detector

> **Language note.** This brief was originally written in Spanish. It is now in English because the repo-wide language rule was superseded by [ADR 0001](adr/0001-english-only.md). Where the original text is out of date (Python version, the learning doc layout, the package name), it has been updated during the translation.

> This file is the starting point of the repo. Read all of it before doing anything.
> It lives at `docs/BRIEF.md`. Do not delete it: it is the source of the initial decisions.

## 0. Purpose: this is for LEARNING

The main goal of the project is for the repo owner to **learn digital signal processing (DSP), music information retrieval (MIR) and guitar physics**. A working detector is the secondary goal.

Concrete consequences for you, the agent:

1. **Every feat includes learning documentation** (see section 5). A feat without its doc is not finished.
2. **Our own implementations are mandatory** for all the core DSP: STFT, CQT, onset detection, HPSS, harmonic summation, NMF, f0 estimation with inharmonicity, the tuning model, fingering and Viterbi. They are not replaced by calls to librosa or to high-level scipy (`scipy.signal.stft`, `librosa.cqt`, etc.). `numpy.fft` and numpy's linear algebra may be used as primitives.
3. **librosa is the oracle** (A/B comparison), never a dependency of the core. See section 3.3.
4. **Clarity is preferred over performance.** If an optimization obscures the math, it goes in a separate function, with the simple version as the reference and a test that compares both.
5. When there is a design decision with teaching value (for example, which window to use), **explain the alternatives** in the doc instead of choosing silently.

## 1. What we are building

A tool that, from guitar audio, detects:

1. The exact notes with their octave (for example `A2 E3 G#3 C#4`) and the tuning deviation of each one in cents.
2. The chord name, with inversion and extensions (`Amaj7/E`, `Amaj9 (no 5th)`).
3. The **3 most likely fingerings (string, fret)**, each with its probability, drawn on a fretboard.
4. A history of the voicings used.

It comes with a **local web debugger** that shows each stage of the pipeline.

Initial scope: **clean guitar through a DI, offline analysis of clips**. Microphone, effects and real time arrive in phase 6.

## 2. Conceptual pipeline

```
audio → preprocessing → time-frequency (own STFT/CQT) → onsets → HPSS
      → simultaneous multi-note estimation (harmonic summation + cancellation, NMF)
      → precise f0 + inharmonicity + cents
      → chord name (theory)
      → fingering: constrained enumeration + ergonomic prior + acoustic likelihood
        (tuning model per string and fret)
      → Viterbi across chords; EM/Kalman for the tuning parameters
```

### 2.1 Tuning model (reference for phases 4 and 5)

The tuning error is modeled **per string and fret, not per chord degree**, because the causes are physical:

$$c_{obs} = 1200\log_2\frac{f}{f_{ET}} = \mu_g + \delta_s + \eta(s,k) + \varepsilon$$

- $\mu_g$: global offset. It is estimated with the **circular mean** of $\theta = 2\pi c/100$ (von Mises distribution).
- $\delta_s$: offset of string $s$. $\eta(s,k)$: intonation at fret $k$ (bridge compensation, finger pressure).
- $\varepsilon$: Student-t, with a scale that comes from the measurement uncertainty (Cramér-Rao bound: $\mathrm{var}(\hat f)\propto 1/(\mathrm{SNR}\cdot N^3)$) plus the playing uncertainty.
- f0 is obtained by fitting $f_n = n f_0\sqrt{1+Bn^2}$ by weighted least squares over all the partials.
- The likelihood of a fingering $F=\{(s_i,k_i)\}$ is the product of those terms and the timbre terms.
- The assigned strings are latent variables, so they are learned with **EM**. Drift during the session is tracked with a **Kalman filter per string** (modeled as a random walk).

## 3. Stack

### 3.1 Core
- **Python 3.13+** (librosa 1.1 needs it), dependencies with **uv**.
- **numpy** as the only numerical dependency of the core. **scipy** only for isolated primitives (optimization, `scipy.special`), justified in the PR.
- **ruff** (lint and format) and **pyright** in strict mode on the core package.
- **pytest** and **hypothesis** (property tests on synthetic signals).
- **import-linter** with a contract that forbids the core from importing `librosa`, `dash` or `plotly`.

### 3.2 Local web debugger
- **Dash** (with Plotly). Callbacks to synchronize zoom and cursor between views, WebGL plots (`scattergl`, `heatmapgl` or the current equivalent) for large spectrograms, and `html.Audio` to listen to the clip and to each separated component.
- **3D views** (owner's requirement):
  - **Surface or waterfall** of time × frequency × magnitude, for the STFT and the CQT. It has to be downsampled so the browser does not die.
  - **Phasor helix**: the signal multiplied by $e^{-i2\pi f t}$, drawn in (t, Re, Im), with a frequency slider, to *see* why the transform "detects" a frequency (the center of mass moves away from the axis when the frequency matches).
  - Optional later: the analytic signal (Hilbert) in 3D.
- **kaleido** to export static figures (PNG/SVG) to `docs/figures/`.
- Before closing the choice, check in the current official Dash and Plotly docs that this is still the recommended way. If you find something clearly better (for example Panel or HoloViews for linked views), propose it in an issue **before** changing.

### 3.3 A/B against librosa
- librosa goes in the `dev`/`debug` dependency group, never in the core.
- For each own implementation that has a librosa equivalent (STFT, CQT, onset strength, HPSS, chroma):
  - an adapter in `reference/` that calls librosa with equivalent parameters;
  - an **equivalence test** with a documented tolerance (and the reason for the tolerance: normalization, padding, window type);
  - in the debugger, an **A/B view**: ours | librosa | difference (in dB), plus metrics (maximum error, RMS error, correlation).
- If the difference cannot be reduced, **why** is documented in the learning doc. That is also learning.

### 3.4 Data
- Synthetic: Karplus-Strong with inharmonicity, delay between strings in the strum, and configurable detuning. With a fixed seed and exact ground truth.
- **GuitarSet** as real ground truth (hexaphonic pickup with string and fret annotations). It is downloaded with a script; **heavy audio is not committed**.
- Metrics with **mir_eval** (dev dependency).

### 3.5 CI
GitHub Actions: `ruff check`, `ruff format --check`, `pyright`, `lint-imports`, `pytest`. It runs on PRs and on pushes to `main`.

## 4. Workflow

### 4.1 Skills (installed with a lock)
The main agent is **Kiro CLI**. Skills are installed at project level with the skills.sh CLI, which writes `.agents/skills/` and `skills-lock.json`. **Both are committed.**

```bash
npx skills@latest add mattpocock/skills -a kiro-cli -p \
  -s setup-matt-pocock-skills grill-me grill-with-docs grilling triage \
     to-spec to-tickets implement tdd code-review pr diagnosing-bugs \
     research domain-modeling codebase-design prototype teach handoff \
     writing-for-agents wait-what
npx skills@latest add cathrynlavery/diagram-design -a kiro-cli -p
```

- Check the names with `npx skills@latest add mattpocock/skills -l` before installing. If any changed, say so.
- To restore: `npx skills@latest install --frozen-lockfile`. To update: `npx skills@latest update -p`, with its own commit `chore(skills): ...`.
- **Do not install other community skills without asking the owner first**, with the link and the reason.
- In Kiro, Matt's "user-invoked" skills (the ones that are `/grill-me` in other agents) are activated by asking for them by name.

### 4.2 Initial setup (`setup-matt-pocock-skills`)
Answers already decided:
- Issue tracker: **GitHub** (private repo, with `gh`).
- Triage labels: **the ones the skill ships by default**.
- Docs location: glossary and ADRs where the skill puts them by default. Learning docs go in `docs/learn/`.

### 4.3 Cycle per feat
1. `grill-with-docs` (or `grill-me`) with the owner to align on the feat and the vocabulary.
2. `to-spec` → issue with the spec.
3. `to-tickets` → tracer-bullet tickets with their dependencies (which ones block which).
4. `triage` to move the issues through the states.
5. One branch per ticket: `feat/<issue-number>-<slug>`, `fix/...`, `docs/...`.
6. `implement` (uses `tdd`: red test first).
7. Learning doc and figures (section 5).
8. `code-review` → PR with the `pr` skill, which references the issue (`Closes #n`).
9. **There is no merge without the owner's approval. There is no direct push to `main`.**

## 5. Learning documentation (mandatory per feat)

- Location: one folder per doc, `docs/learn/NN-slug/` (NN is sequential). Its `README.md` is the main page and follows the template below. An index in `docs/learn/README.md` gives the recommended reading order.
- Folder layout:
  - `README.md`: the main page.
  - Optional subpages (`<subpage>.md`) next to it, for deep dives that would make the main page too long.
  - `examples/`: runnable code, covered by the test suite.
  - `notebooks/`: marimo notebooks, as plain `.py` files.
  - Figures go in `docs/figures/NN-slug/`.
- Language: **English**, like everything else in the repo (see [ADR 0001](adr/0001-english-only.md)).
- Math in GitHub LaTeX (`$...$` and `$$...$$`).
- Diagrams: the **diagram-design** skill (HTML+SVG in `docs/diagrams/`, linked from the doc). When possible, **prefer the real figures from the debugger** (`docs/figures/`).
- Every figure is generated with a reproducible command and a fixed seed, for example `uv run python -m debugger.export <figure>`. The doc includes that command.

Template for the main page (`README.md`):

```markdown
# NN. Title

## What problem it solves in the project
## Intuition (no formulas)
## Math
   Definitions, derivation of the essentials, assumptions.
## Physics / electronics / computing
   Whatever applies: strings, ADC and sampling, aliasing, float32 precision,
   complexity (why the FFT is O(N log N)), latency, memory.
## How it translates to code
   Links to file:line. Mapping of math symbol → variable.
## Reproducible experiment
   Command, figure, and what to observe in it.
## A/B against librosa (if applicable)
   Measured differences and their cause.
## Common mistakes and limits
## Further reading
   Papers and books (for example Müller, "Fundamentals of Music Processing";
   Klapuri 2006; Fitzgerald 2010; Brown 1991 for the CQT).
```

When you add a new term, update the glossary (the `domain-modeling` skill manages it).

## 6. Suggested repo structure

```
AGENTS.md
README.md
LICENSE                      # MIT
GLOSSARY.md                  # managed by Matt's skills
docs/
  BRIEF.md                   # this file
  adr/
  learn/
    README.md                # index
    NN-slug/                 # one folder per learning doc
      README.md
      examples/
      notebooks/
  diagrams/
  figures/
    NN-slug/
src/chordp/
  dsp/        stft, windows, cqt, onset, hpss, peaks, preprocess
  pitch/      salience (Klapuri), nmf, f0 (inharmonicity)
  tuning/     hierarchical model, circular mean, EM, Kalman
  theory/     chord names, intervals, inversions
  fretboard/  fingering enumeration, costs, viterbi
  synth/      karplus_strong, chords, effects (for the test bench)
reference/    librosa adapters (dev only)
debugger/     Dash app, views, figure export
scripts/      GuitarSet download, etc.
tests/
```

The package name, `chordp`, was chosen by the owner.

## 7. AGENTS.md (create it in phase 0)

It has to be short and point to this brief. It must contain at least:

- **Educational purpose** (summary of section 0) and the rule that every feat carries its doc in `docs/learn/`.
- **Mandatory Conventional Commits** (`feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `chore`, `ci`, `build`), with optional scope (`feat(dsp): own STFT with Hann window`). Validated with the `conventional-pre-commit` hook from pre-commit and in CI.
- Workflow with issues, triage and PRs (section 4.3). No push to `main` and no merge without approval.
- The own-core rule and librosa only as an oracle (section 3.3), enforced by import-linter.
- It is forbidden to install community skills or new dependencies without telling the owner.
- It is forbidden to commit heavy audio or datasets.
- Commands: `uv sync`, `uv run pytest`, `uv run ruff check`, `uv run pyright`, `uv run lint-imports`, `uv run python -m debugger`.
- Definition of Done per feat: green tests, learning doc, reproducible figure, updated glossary, PR that references the issue.

Use the `writing-for-agents` skill to write it.

## 8. Roadmap

Each phase is a spec with its tickets. Do not start a phase without closing the previous one and going through `grill-me` with the owner.

| Phase | Content | Acceptance criterion | Expected learning docs |
|---|---|---|---|
| **0. Bootstrap** | Repo, uv, tools, CI, pre-commit, skills with lock, `setup-matt-pocock-skills`, AGENTS.md, MIT LICENSE, structure | Green CI with a trivial test; `skills-lock.json` committed | `00-how-to-use-this-repo/` |
| **1. Synthetic bench and base debugger** | Karplus-Strong with inharmonicity and strumming; own STFT and windows; Dash with waveform, STFT A/B against librosa, 3D waterfall and phasor helix | Own STFT ≈ librosa within the documented tolerance; the views stay in sync | Sampling and aliasing; DFT/FFT and phasors; windows and spectral leakage; time-frequency uncertainty; string physics and Karplus-Strong |
| **2. CQT, onsets, HPSS, multiple notes** | Own CQT (36 bins/octave) with A/B; spectral flux with adaptive threshold; HPSS; peaks with parabolic interpolation and cents; harmonic summation with iterative cancellation | Per-note recall/precision (mir_eval) on the synthetic bench, reported in the PR | CQT; onset detection; median filters and HPSS; harmonic series and octave ambiguity |
| **3. Calibration and NMF** | Calibration session per (string, fret); NMF with beta divergence and a sparsity penalty; activations view | Improvement measured against phase 2 on the synthetic bench and on GuitarSet | NMF and multiplicative updates; divergences; sparsity |
| **4. Theory and fingering** | Chord name with inversions and omitted notes; constrained fingering enumeration; ergonomic cost; f0 with inharmonicity; likelihood with the tuning model; top-3 with probabilities on the fretboard | Top-1 and top-3 fingering against GuitarSet | Intervals and pitch-class sets; Bayesian inference; Student-t and robustness; inharmonicity and least squares; circular statistics |
| **5. Temporal context and learning** | Viterbi across chords; EM for δ_s and η; Kalman for the drift | Top-1 improvement against phase 4 | HMM and Viterbi; EM; Kalman filter |
| **6. Real world** | Microphone (no voice processing), spectral whitening, synthetic effects (distortion/intermodulation, chorus, reverb, compression), causal real time | Degradation measured per effect; latency measured | Microphone response; intermodulation; causal processing and real-time buffers |

## 9. First session of the agent

1. Read this brief and confirm with the owner: the package name and the URL of the private repo.
2. Verify `gh auth status` and that the remote repo is the right one. **If it does not match what is expected, stop and ask.**
3. Install the skills (section 4.1) and run `setup-matt-pocock-skills` with the answers from section 4.2.
4. Run `grill-me` on phase 0, then `to-spec` and `to-tickets`.
5. Implement phase 0 by tickets, in PRs.
