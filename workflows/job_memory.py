"""Memory of running jobs, from Linux's /proc: the peak of a program with all it has started, and what the machine has left.

A job of several MPI processes shares libraries and message buffers. So the memory of a process is its proportional set size (PSS),
in which a shared page counts in parts that add up to one, and the sum over the processes is what the job really occupies.

On systems without /proc nothing is measured. Needs neither MPI nor Firedrake.
"""

from __future__ import annotations

import threading
from pathlib import Path

PROC = Path("/proc")
GB = 1024.0**3
#: seconds between two measurements; shorter peaks can be missed
INTERVAL = 2.0


def read_kilobytes(path: Path, key: str) -> float | None:
    """Return a value in bytes from a file of lines ``<key>: <number> kB``, or None if it cannot be read."""
    try:
        for line in path.read_text(encoding="ascii", errors="replace").splitlines():
            if line.startswith(f"{key}:"):
                return 1024.0 * float(line.split()[1])
    except OSError:  # the process has ended, or belongs to someone else
        pass
    return None


def available_gb() -> float | None:
    """The memory that programs can still get without swapping, or None if unknown."""
    value = read_kilobytes(PROC / "meminfo", "MemAvailable")
    return None if value is None else value / GB


def total_gb() -> float | None:
    """The machine's memory, or None if unknown."""
    value = read_kilobytes(PROC / "meminfo", "MemTotal")
    return None if value is None else value / GB


def with_descendants(root: int) -> set[int]:
    """Return a process and all that it has started, directly or not, as far as they still run."""
    children: dict[int, list[int]] = {}
    for path in PROC.glob("[0-9]*/stat"):
        try:
            # the name in parentheses may contain anything, so count from its end: state, parent
            parent = int(path.read_text(encoding="ascii", errors="replace").rpartition(")")[2].split()[1])
        except (OSError, IndexError, ValueError):
            continue
        children.setdefault(parent, []).append(int(path.parent.name))
    found, left = set(), [root]
    while left:
        process = left.pop()
        if process not in found:
            found.add(process)
            left.extend(children.get(process, []))
    return found


def memory_gb(root: int) -> float:
    """The memory of a process and all that it has started; 0 if none of them runs any more."""
    total = 0.0
    for process in with_descendants(root):
        used = read_kilobytes(PROC / str(process) / "smaps_rollup", "Pss")
        if used is None:
            used = read_kilobytes(PROC / str(process) / "status", "VmRSS")
        total += used or 0.0
    return total / GB


class PeakMemory:
    """The largest memory of one or several programs that run one after the other.

    Example::

        peak = PeakMemory()
        with peak.watching(process.pid):
            process.wait()
        peak.gb          # None if nothing could be measured
    """

    def __init__(self, interval: float = INTERVAL):
        """Measure every so many seconds."""
        self.interval, self.gb = interval, None
        self._stop, self._thread, self._root = threading.Event(), None, 0

    def watching(self, root: int) -> PeakMemory:
        """Watch this process and its descendants within the following with block."""
        self._root = root
        return self

    def __enter__(self) -> PeakMemory:
        """Start measuring."""
        self._stop.clear()
        if (PROC / "meminfo").exists():
            self._thread = threading.Thread(target=self._measure, args=(self._root,), daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        """Stop measuring."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def _measure(self, root: int) -> None:
        """Measure until told to stop, at least once."""
        while True:
            used = memory_gb(root)
            if used > 0.0:
                self.gb = max(self.gb or 0.0, used)
            if self._stop.wait(self.interval):
                return
