"""Start the debugger: `uv run python -m debugger [--port N] [--debug] [--docs-url URL]`.

`uv run python -m debugger.stack` runs it together with the docs site and keeps both running.
"""

import argparse

from debugger.app import DOCS_URL, build_app
from debugger.composition import load_registry


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m debugger", description=__doc__)
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--debug", action="store_true", help="Dash hot reload and error panel")
    parser.add_argument("--docs-url", default=DOCS_URL, help="where the docs site is served")
    args = parser.parse_args(argv)
    build_app(load_registry(), docs_url=args.docs_url).run(
        host="127.0.0.1", port=args.port, debug=args.debug
    )


if __name__ == "__main__":
    main()
