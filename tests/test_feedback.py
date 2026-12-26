"""The feedback inbox: one JSON line per note."""

import json
import multiprocessing
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from debugger.feedback import MAX_TEXT, MAX_URL, git_commit, save_note

PANELS = ("general", "clip")


def _save(
    inbox: Path,
    text: str = "the peak is off",
    kind: str = "bug",
    panel: str = "clip",
    url: str = "http://127.0.0.1:8050/?seed=3",
) -> dict[str, str]:
    return save_note(
        inbox, text=text, kind=kind, panel=panel, panels=PANELS, url=url, commit="abc123"
    )


def _lines(inbox: Path) -> list[dict[str, str]]:
    return [json.loads(line) for line in inbox.read_text("utf-8").splitlines()]


def test_a_note_is_one_json_line_with_every_field(tmp_path: Path) -> None:
    inbox = tmp_path / "feedback" / "inbox.jsonl"
    saved = _save(inbox)
    (note,) = _lines(inbox)
    assert note == saved
    assert set(note) == {"id", "timestamp", "text", "kind", "panel", "url", "commit"}
    assert note["text"] == "the peak is off"
    assert (note["kind"], note["panel"], note["commit"]) == ("bug", "clip", "abc123")
    assert note["url"] == "http://127.0.0.1:8050/?seed=3"
    assert datetime.fromisoformat(note["timestamp"]).utcoffset() == timedelta(0)


def test_notes_are_appended_with_distinct_ids(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox.jsonl"
    first, second = _save(inbox, "one"), _save(inbox, "two")
    assert [n["text"] for n in _lines(inbox)] == ["one", "two"]
    assert first["id"] != second["id"]


@pytest.mark.parametrize("text", ["", "   \n\t ", None])
def test_empty_text_is_refused(tmp_path: Path, text: str | None) -> None:
    inbox = tmp_path / "inbox.jsonl"
    with pytest.raises(ValueError, match="empty"):
        _save(inbox, text)  # pyright: ignore[reportArgumentType]
    assert not inbox.exists()


def test_an_unknown_kind_and_an_oversized_text_are_refused(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox.jsonl"
    with pytest.raises(ValueError, match="kind"):
        _save(inbox, kind="rant")
    with pytest.raises(ValueError, match="characters"):
        _save(inbox, "x" * (MAX_TEXT + 1))
    assert not inbox.exists()


def test_a_panel_that_is_not_an_id_and_an_oversized_url_are_refused(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox.jsonl"
    bad_panels: list[object] = ["x" * 100, "a b", "`rm`", "", None, {"x": 1}]
    for panel in bad_panels:
        with pytest.raises(ValueError, match="panel"):
            _save(inbox, panel=panel)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="URL"):
        _save(inbox, url="http://127.0.0.1:8050/?chord=" + "1" * MAX_URL)
    assert not inbox.exists()


def test_hostile_text_stays_on_one_line_and_comes_back_unchanged(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox.jsonl"
    text = 'a\nb\r\n{"id": "fake"}\u2028 $(rm -rf ~) `x` \ud800 ñ'
    _save(inbox, text)
    (note,) = _lines(inbox)
    assert note["text"] == text


def test_a_torn_last_line_does_not_swallow_the_next_note(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox.jsonl"
    inbox.write_bytes(b'{"id": "torn')
    _save(inbox, "after the crash")
    assert json.loads(inbox.read_text("utf-8").splitlines()[1])["text"] == "after the crash"


def test_submissions_at_once_do_not_corrupt_the_inbox(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox.jsonl"
    texts = [f"{i:03d}".ljust(MAX_TEXT, "y") for i in range(40)]
    with ThreadPoolExecutor(8) as threads:
        list(threads.map(lambda t: _save(inbox, t), texts[:20]))
    context = multiprocessing.get_context("spawn")
    processes = [context.Process(target=_save, args=(inbox, t)) for t in texts[20:]]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    assert sorted(n["text"] for n in _lines(inbox)) == texts


def test_the_commit_is_that_of_the_checkout(tmp_path: Path) -> None:
    repo, elsewhere = tmp_path / "repo", tmp_path / "elsewhere"
    elsewhere.mkdir()
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "--no-verify", "-m", "x"], check=True)
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    assert git_commit(repo) == head.stdout.strip()
    assert git_commit(elsewhere) == "unknown"
