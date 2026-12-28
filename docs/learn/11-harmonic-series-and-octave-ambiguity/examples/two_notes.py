"""Harmonic summation on a spectrum small enough for paper: a dict from Hz to height."""

Peaks = dict[int, float]


def salience(peaks: Peaks, f0: int, harmonics: int = 4) -> float:
    return sum(peaks.get(n * f0, 0.0) / n for n in range(1, harmonics + 1))


def cancel(peaks: Peaks, f0: int, harmonics: int = 4) -> Peaks:
    left = dict(peaks)
    for n in range(1, harmonics + 1):
        if n * f0 in left:
            left[n * f0] *= 1 - 1 / n
    return left


def find_notes(peaks: Peaks, candidates: list[int], gamma: float = 0.67) -> list[int]:
    notes: list[int] = []
    total = best_score = 0.0
    while len(notes) < len(candidates):
        free = [f for f in candidates if f not in notes]
        f0 = max(free, key=lambda f: salience(peaks, f))
        total += salience(peaks, f0)
        score = total / (len(notes) + 1) ** gamma
        if score <= best_score:
            break
        notes.append(f0)
        best_score = score
        peaks = cancel(peaks, f0)
    return notes


def string(f0: int, height: float, partials: int = 4) -> Peaks:
    """A string whose partial n has 1/n of the height of the first."""
    return {n * f0: height / n for n in range(1, partials + 1)}


def together(*strings: Peaks) -> Peaks:
    """Peaks at the same frequency become one peak. We add their heights, as if in step."""
    out: Peaks = {}
    for peaks in strings:
        for f, height in peaks.items():
            out[f] = out.get(f, 0.0) + height
    return dict(sorted(out.items()))
