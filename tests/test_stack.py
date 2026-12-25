"""The local stack: a supervisor over real processes, and the one command itself."""

import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path

import pytest

from debugger.stack import Service, next_delay, services, supervise

REPO = Path(__file__).resolve().parents[1]


def _wait_for(condition: Callable[[], bool], timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.05)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _pids(path: Path) -> list[int]:
    return [int(p) for p in path.read_text().split()] if path.exists() else []


def _service(code: str, *args: object) -> Service:
    return Service("probe", (sys.executable, "-c", code, *map(str, args)), "http://probe")


# A server that, like Dash's reloader, has a child of its own. Both record their pid.
PARENT_AND_CHILD = """
import os, subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", sys.argv[2]])
with open(sys.argv[1], "a") as f:
    f.write(f"{os.getpid()} {child.pid} ")
time.sleep(float(sys.argv[3]))
"""
SLEEP = "import time; time.sleep(60)"
STUBBORN = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"


def _run(service: Service, until: Callable[[], bool], **kwargs: float) -> list[str]:
    log: list[str] = []
    supervise([service], until, log=log.append, **kwargs)
    return log


def test_the_delay_doubles_up_to_a_cap_and_resets_after_a_good_run() -> None:
    delays, delay = [], None
    for _ in range(7):
        delay = next_delay(delay, ran_for=0.1)
        delays.append(delay)
    assert delays == [1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0]
    assert next_delay(delay, ran_for=60.0) == 1.0


def test_a_service_that_exits_is_restarted_with_a_growing_delay(tmp_path: Path) -> None:
    starts = tmp_path / "starts"
    code = "import sys, time; open(sys.argv[1], 'a').write(f'{time.monotonic()} '); sys.exit(3)"
    log = _run(
        _service(code, starts),
        lambda: starts.exists() and len(starts.read_text().split()) >= 4,
        first=0.2,
    )
    times = [float(t) for t in starts.read_text().split()]
    gaps = [b - a for a, b in pairwise(times)]
    assert gaps[0] >= 0.2
    assert gaps[1] >= 0.4
    assert gaps[2] >= 0.8
    assert any("exited with code 3" in line for line in log)


@pytest.mark.parametrize("child", [SLEEP, STUBBORN], ids=["child", "child ignoring SIGTERM"])
def test_stopping_leaves_no_process_behind(tmp_path: Path, child: str) -> None:
    pids = tmp_path / "pids"

    def started() -> bool:
        time.sleep(0.3)  # let the child set its signal handler
        return len(_pids(pids)) >= 2

    _run(_service(PARENT_AND_CHILD, pids, child, 60), started, grace=1.0)
    assert len(_pids(pids)) == 2
    _wait_for(lambda: not any(map(_alive, _pids(pids))), 5)


def test_a_restart_first_ends_what_the_dead_server_left_behind(tmp_path: Path) -> None:
    pids = tmp_path / "pids"
    seen: list[bool] = []

    def restarted() -> bool:
        found = _pids(pids)
        if len(found) >= 4:
            seen.append(_alive(found[1]))  # the first child, orphaned by its parent's exit
            return True
        return False

    _run(_service(PARENT_AND_CHILD, pids, SLEEP, 0.1), restarted, first=0.1)
    assert seen == [False]
    _wait_for(lambda: not any(map(_alive, _pids(pids))), 5)


def test_the_stack_is_the_debugger_with_hot_reload_and_the_docs_on_localhost() -> None:
    debugger, docs = services(port=8065, docs_port=8066)
    assert debugger.url == "http://127.0.0.1:8065"
    assert docs.url == "http://127.0.0.1:8066"
    assert "--debug" in debugger.command
    assert debugger.command[debugger.command.index("--docs-url") + 1] == docs.url
    assert "127.0.0.1:8066" in docs.command


def _answers(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=1) as response:
            return response.status == 200
    except OSError:
        return False


def _processes_with(text: str) -> list[int]:
    out = subprocess.run(
        ["ps", "-A", "-ww", "-o", "pid=,command="], capture_output=True, text=True, check=True
    ).stdout
    return [int(line.split()[0]) for line in out.splitlines() if text in line]


def test_one_command_serves_both_and_ctrl_c_stops_both(tmp_path: Path) -> None:
    port, docs_port = _free_port(), _free_port()
    out = tmp_path / "out"
    command = [sys.executable, "-m", "debugger.stack", "--port", str(port)]
    command += ["--docs-port", str(docs_port)]
    with out.open("w") as log:
        stack = subprocess.Popen(command, cwd=REPO, stdout=log, stderr=log, start_new_session=True)
    urls = [f"http://127.0.0.1:{port}", f"http://127.0.0.1:{docs_port}"]
    try:
        _wait_for(lambda: all(map(_answers, urls)))
        assert all(url in out.read_text() for url in urls)
        stack.send_signal(signal.SIGINT)
        assert stack.wait(30) == 0
    finally:
        if stack.poll() is None:
            stack.send_signal(signal.SIGTERM)
            stack.wait(30)
    _wait_for(lambda: not any(map(_answers, urls)), 5)
    for marker in (f"--port {port}", f"127.0.0.1:{docs_port}"):
        assert _processes_with(marker) == [], out.read_text()
