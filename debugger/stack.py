"""Keep the debugger and the docs site running: `uv run python -m debugger.stack`.

Both listen on 127.0.0.1 only. A server that exits is started again, after a delay that doubles
while it keeps failing. A port that is already taken at the
start is an error. Ctrl-C (or SIGTERM, or closing the terminal) stops both.

Each server runs in its own process group, so that stopping it also stops what it started: with
hot reload, the debugger is a watcher process with the server as its child.
"""

import argparse
import contextlib
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from debugger.feedback import INBOX, REPO

HOST = "127.0.0.1"
FIRST_DELAY, MAX_DELAY = 1.0, 30.0  # seconds before a restart
# With hot reload the debugger exits on a syntax error, so its delay stays short: the fix is up
# again within seconds.
DEBUGGER_MAX_DELAY = 5.0
STABLE = 30.0  # a server that ran this long was not failing: its delay starts over
GRACE = 5.0  # seconds between SIGTERM and SIGKILL


@dataclass(frozen=True)
class Service:
    name: str
    command: tuple[str, ...]
    url: str
    max_delay: float = MAX_DELAY


def services(port: int, docs_port: int) -> tuple[Service, Service]:
    """The debugger, with hot reload, and the docs site."""
    url, docs_url = f"http://{HOST}:{port}", f"http://{HOST}:{docs_port}"
    python = sys.executable
    debugger = (python, "-m", "debugger", "--port", str(port), "--debug", "--docs-url", docs_url)
    docs = (python, "-m", "zensical", "serve", "--dev-addr", f"{HOST}:{docs_port}")
    return (
        Service("debugger", debugger, url, DEBUGGER_MAX_DELAY),
        Service("docs", docs, docs_url),
    )


def taken_port(ports: Iterable[int]) -> int | None:
    """The first of `ports` that something already listens on, or None."""
    for port in ports:
        with socket.socket() as probe:
            probe.settimeout(1)
            # A connection finds a listener on any address; on macOS the bind below would
            # succeed next to one on 0.0.0.0.
            if probe.connect_ex((HOST, port)) == 0:
                return port
        with socket.socket() as probe:
            # Without this, the connections of a stack that just stopped would count as taken.
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind((HOST, port))
            except OSError:
                return port
    return None


def next_delay(
    previous: float | None, ran_for: float, first: float = FIRST_DELAY, cap: float = MAX_DELAY
) -> float:
    """Seconds to wait before a restart. `previous` is None after the first exit."""
    if previous is None or ran_for >= STABLE:
        return first
    return min(2 * previous, cap)


@dataclass
class _Running:
    service: Service
    process: subprocess.Popen[bytes] | None = None
    started: float = 0.0
    delay: float | None = None
    restart_at: float = 0.0


def _start(service: Service) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        service.command, cwd=REPO, stdin=subprocess.DEVNULL, start_new_session=True
    )


def _signal_group(process: subprocess.Popen[bytes], number: int) -> bool:
    """Send `number` to the process group. False when no process is left in it."""
    process.poll()  # reap the leader, or it stays in the group as a zombie
    try:
        os.killpg(process.pid, number)
    except ProcessLookupError:
        return False
    except PermissionError:  # macOS: only zombies left, which their parent will reap
        return True
    return True


def _end(processes: Sequence[subprocess.Popen[bytes]], grace: float) -> None:
    """Stop every process of every group: SIGTERM, then SIGKILL for what is left."""
    left = [p for p in processes if _signal_group(p, signal.SIGTERM)]
    deadline = time.monotonic() + grace
    while left and time.monotonic() < deadline:
        time.sleep(0.05)
        left = [p for p in left if _signal_group(p, 0)]
    for process in left:
        _signal_group(process, signal.SIGKILL)
    for process in processes:
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(grace)


def supervise(
    wanted: Sequence[Service],
    stopping: Callable[[], bool],
    *,
    log: Callable[[str], None],
    first: float = FIRST_DELAY,
    grace: float = GRACE,
) -> None:
    """Run the services, restarting those that exit, until `stopping()` is true."""
    running = [_Running(service) for service in wanted]
    try:
        while not stopping():
            for r in running:
                now = time.monotonic()
                if r.process is None:
                    if now >= r.restart_at:
                        r.process, r.started = _start(r.service), now
                elif (code := r.process.poll()) is not None:
                    _end([r.process], grace)  # its children may still hold the port
                    r.process = None
                    r.delay = next_delay(r.delay, now - r.started, first, r.service.max_delay)
                    r.restart_at = time.monotonic() + r.delay
                    log(f"{r.service.name} exited with code {code}; restarting in {r.delay:g} s")
            time.sleep(0.05)
    finally:
        _end([r.process for r in running if r.process is not None], grace)


def _log(message: str) -> None:
    print(f"[stack] {message}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m debugger.stack", description=__doc__)
    parser.add_argument("--port", type=int, default=8050, help="port of the debugger")
    parser.add_argument("--docs-port", type=int, default=8000, help="port of the docs site")
    args = parser.parse_args(argv)
    if args.port == args.docs_port:
        parser.error("--port and --docs-port must differ")
    if (port := taken_port((args.port, args.docs_port))) is not None:
        parser.error(
            f"port {port} is already in use. Stop what listens on it "
            f"(lsof -nP -iTCP:{port} -sTCP:LISTEN) or pass --port / --docs-port."
        )

    received: list[int] = []
    # The handler only takes note: the loop stops the servers, so no start is interrupted.
    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        if number == signal.SIGHUP and signal.getsignal(number) == signal.SIG_IGN:
            continue  # nohup
        signal.signal(number, lambda n, _frame: received.append(n))

    wanted = services(args.port, args.docs_port)
    for service in wanted:
        _log(f"{service.name}: {service.url}")
    _log(f"feedback inbox: {INBOX}")
    _log("Ctrl-C stops both")
    supervise(wanted, lambda: bool(received), log=_log)
    _log("stopped")


if __name__ == "__main__":
    main()
