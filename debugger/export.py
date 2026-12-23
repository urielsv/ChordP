"""Export doc figures as PNG at 2x scale.

    uv run python -m debugger.export <figure> [--seed N]
    uv run python -m debugger.export --list

Kaleido 1.x drives Chrome. If Chrome is missing, run `uv run plotly_get_chrome`.
"""

import argparse
from pathlib import Path

from debugger.figures import FIGURES

REPO_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = REPO_ROOT / "docs" / "figures"
SCALE = 2
DEFAULT_SEED = 0


def export(name: str, seed: int = DEFAULT_SEED, out_dir: Path = FIGURES_DIR) -> Path:
    spec = FIGURES[name]
    path = out_dir / spec.doc / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    spec.builder(seed).write_image(path, scale=SCALE)
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m debugger.export", description=__doc__)
    parser.add_argument("figure", nargs="?", choices=[*FIGURES, "all"])
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--list", action="store_true", help="list figure names")
    args = parser.parse_args(argv)
    if args.list:
        print("\n".join(FIGURES))
        return
    if args.figure is None:
        parser.error("give a figure name, 'all' or --list")
    for name in FIGURES if args.figure == "all" else [args.figure]:
        print(export(name, args.seed))


if __name__ == "__main__":
    main()
