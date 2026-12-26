"""Print the score table of an estimator: `uv run python -m bench module:function`."""

import argparse
import importlib
from collections.abc import Sequence

from bench.clips import BENCH_SEED, bench_clips, random_clips
from bench.run import by_clip, evaluate_strums, format_size_table, format_table
from bench.score import DEFAULT_TOLERANCE_CENTS


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m bench", description=__doc__)
    parser.add_argument("estimator", help="module:function, e.g. bench.estimators:loudest_peak")
    parser.add_argument("--tolerance-cents", type=float, default=DEFAULT_TOLERANCE_CENTS)
    parser.add_argument("--seed", type=int, default=BENCH_SEED, help="seed of the clip set")
    parser.add_argument(
        "--clips",
        choices=("bench", "random"),
        default="bench",
        help="the fixed chords, or random voicings that the seed picks",
    )
    parser.add_argument("--by-size", action="store_true", help="group by number of notes")
    args = parser.parse_args(argv)
    module, separator, name = args.estimator.partition(":")
    if not separator:
        parser.error("the estimator must be given as module:function")
    estimator = getattr(importlib.import_module(module), name)
    clips = random_clips(args.seed) if args.clips == "random" else bench_clips(args.seed)
    results = evaluate_strums(estimator, clips, tolerance_cents=args.tolerance_cents)
    print(f"{args.clips} clips, seed {args.seed}, tolerance {args.tolerance_cents:g} cents")
    print(format_size_table(results) if args.by_size else format_table(by_clip(results)))


if __name__ == "__main__":
    main()
