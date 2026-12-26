"""Make the sibling `constant_q` modules importable (pytest runs with `--import-mode=importlib`)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
