"""The feedback inbox: a local file with one JSON object per line. Nothing here uses the network.

`docs/agents/feedback.md` describes the format and how an agent triages it.
"""

import fcntl
import json
import os
import subprocess
import uuid
from collections.abc import Collection
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
INBOX = REPO / "feedback" / "inbox.jsonl"  # gitignored
KINDS = ("bug", "idea", "question")
MAX_TEXT = 10_000  # characters
MAX_URL = 4_096  # characters; a URL with every setting and flag is a few hundred


def git_commit(directory: Path = REPO) -> str:
    """The commit checked out in `directory`, or "unknown"."""
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return done.stdout.strip()


def save_note(
    inbox: Path,
    *,
    text: str | None,
    kind: str,
    panel: str,
    panels: Collection[str],
    url: str,
    commit: str,
) -> dict[str, str]:
    """Append a note to `inbox` and return it. Raises ValueError on a note it refuses.

    The request comes from a browser, so nothing in it is taken on trust: `panel` must be one of
    `panels`, and the text and the URL have a maximum length.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("the note is empty")
    if len(text) > MAX_TEXT:
        raise ValueError(f"the note is over {MAX_TEXT} characters")
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}; choose from {KINDS}")
    if panel not in tuple(panels):  # a tuple, so that an unhashable value is only "not in"
        raise ValueError("unknown panel")
    if len(url) > MAX_URL:
        raise ValueError(f"the settings URL is over {MAX_URL} characters")
    note = {
        "id": uuid.uuid4().hex[:12],
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "text": text,
        "kind": kind,
        "panel": panel,
        "url": url,
        "commit": commit,
    }
    _append(inbox, json.dumps(note).encode("ascii"))  # ensure_ascii: no raw line breaks
    return note


def _append(path: Path, line: bytes) -> None:
    """Add `line` to the file while holding a lock, so that writers do not interleave."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as file:  # append mode: every write goes to the end
        fcntl.flock(file, fcntl.LOCK_EX)  # released on close
        if file.seek(0, os.SEEK_END):
            file.seek(-1, os.SEEK_END)
            if file.read(1) != b"\n":  # a writer died halfway: keep its fragment apart
                line = b"\n" + line
        file.write(line + b"\n")
        file.flush()
