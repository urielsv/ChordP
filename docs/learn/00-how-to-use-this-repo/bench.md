# The evaluation bench

The bench answers one question with a number: given the audio of a strum, which notes does an **Estimator** find? It renders a seeded set of clips with exact [ground truth](../../glossary.md), runs the estimator on every strum and prints a table.

## Run it

```bash
uv run python -m bench bench.estimators:loudest_peak
```

The argument is `module:function`. The function takes the audio of one strum and its sample rate and returns frequencies in Hz:

```python
def estimator(segment: Signal, *, sr: int) -> Sequence[float]: ...
```

The options are `--tolerance-cents` (default 50) and `--seed` (default 0), which picks the clips. `bench.estimators` holds two trivial estimators: `silent` reports nothing, and `loudest_peak` reports the frequency of the largest FFT bin. It also holds the note stage behind two transforms: `harmonic_summation_stft`, and `harmonic_summation_log` on logarithmic bins.

Two more options change what is measured:

- `--by-size` groups the strums by number of different pitches, and keeps those with an octave among them apart.
- `--clips random` replaces the fixed chords with random voicings that the seed picks. Every chord of the fixed set holds an octave, and its voicings are the same for every seed. To tune an estimator, use random voicings with some seeds, and report others.

The bench hands the estimator each strum already cut at its true onset and end, so the table measures note estimation alone. Onset detection will be scored apart ([#52](https://github.com/urielsv/ChordP/issues/52)).

## The output

This is `loudest_peak` with seed 0:

```text
bench clips, seed 0, tolerance 50 cents
category      synth           strums pitches matched missed octave extra recall precision
open chords   additive             8      41       8     33      0     0  19.5%    100.0%
open chords   karplus-strong       8      41       5     36      3     0  12.2%     62.5%
barre chords  additive             6      33       6     27      0     0  18.2%    100.0%
barre chords  karplus-strong       6      33       4     29      2     0  12.1%     66.7%
single notes  additive             8       8       8      0      0     0 100.0%    100.0%
single notes  karplus-strong       8       8       3      5      2     3  37.5%     37.5%
octave pairs  additive             6      12       6      6      0     0  50.0%    100.0%
octave pairs  karplus-strong       6      12       2     10      2     2  16.7%     33.3%
detuned       additive             8      41       8     33      0     0  19.5%    100.0%
detuned       karplus-strong       8      41       6     35      2     0  14.6%     75.0%
all           additive            36     135      36     99      0     0  26.7%    100.0%
all           karplus-strong      36     135      20    115     11     5  14.8%     55.6%
total                             72     270      56    214     11     5  20.7%     77.8%
```

## How to read it

Each strum is compared as a **set of pitches**, octave included. Two strings that play the same note count once, so `pitches` can be lower than the number of strings.

| Column | Meaning |
|---|---|
| `pitches` | true pitches, `matched + missed` |
| `matched` | true pitches that got an estimate within the tolerance |
| `missed` | true pitches that got none |
| `octave` | wrong estimates that have the pitch class of a true note, in another octave |
| `extra` | every other wrong estimate |
| `recall` | `matched / (matched + missed)` |
| `precision` | `matched / (matched + octave + extra)`, and 0 if nothing was estimated |

The `all` rows and `total` add the counts first and divide afterwards.

The example shows what to look for. One estimate per strum can never find a whole chord, so recall on chords is low. On the additive synth the loudest bin is always a first partial, because partial $n$ has amplitude $1/n$. On Karplus-Strong a higher partial is often the loudest: an `octave` error when it is partial 2 or 4, and an `extra` note when it is partial 3, which is a fifth above.

## The tolerance

An estimate matches if $1200\,|\log_2(\hat f / f)| \le 50$ cents, where $f$ is the true frequency of a string (`f0_hz`), detune included. 50 cents is half a semitone, and both bounds are inclusive. The same tolerance decides whether a wrong estimate is an octave error.

The matching is the largest one-to-one pairing of estimates and true pitches, computed by [`mir_eval`](https://mir-eval.readthedocs.io/latest/)'s `util.match_events`, the function its multipitch metrics use. Each estimate is matched on its own. An unmatched estimate within the tolerance of a matched pitch is a duplicate and is dropped, and wrong estimates within the tolerance of each other count once.

`mir_eval`'s own multipitch metrics do not fit as they are: they take one frequency per true pitch, while a detuned unison has two, and their chroma scores do not count an extra note an octave above a found one as an octave error.

## The clips

`bench/clips.py` defines them. Each category is one [progression](../../glossary.md) per synth, one second per strum, at 22 050 Hz.

| Category | Content |
|---|---|
| open chords | E, A, D, G, C, Am, Em, Dm |
| barre chords | F, Gm, Bm, C, A, Em |
| single notes | eight positions, from E2 to E5 |
| octave pairs | six pairs of notes an octave apart |
| detuned | the open chords, each string off by 5 to 30 cents |

The seed picks the strum speeds, the detunes and the synth noise. The same seed gives the same clips bit for bit. The next strum stops the strings of the previous one, and every strum that another follows ends in a 5 ms fade.

## Limits

A strum never rings into the next one. This is easier than real playing, where strings keep ringing under the following chord.

## Code

| Part | Where |
|---|---|
| Progressions and their JSON ground truth | [`progression.py`](../../../src/chordp/synth/progression.py) |
| Scorer | [`bench/score.py`](../../../bench/score.py) |
| Clips, runner and command | [`bench/`](../../../bench/__main__.py) |

The bench is outside `chordp`, and import-linter forbids the core from importing `bench` or `mir_eval`.
