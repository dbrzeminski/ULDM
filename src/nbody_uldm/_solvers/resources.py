"""Resource limits and source receipts for installed numerical solvers."""

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
import stat
import sys
import threading
import time


_SOLVERS = Path(__file__).resolve().parent
_PACKAGE = _SOLVERS.parent
_LOCK_BASE = Path("/tmp")
_MEMORY_LIMIT_BYTES = 4_300_000_000
_SAMPLE_INTERVAL_S = 0.02


def validate_output(path):
    """Return a fresh output path with an existing parent outside the package."""
    candidate = Path(path).expanduser()
    output = candidate.resolve()
    if (candidate.is_symlink() or output.exists() or not output.parent.is_dir()
            or output.is_relative_to(_PACKAGE)):
        raise ValueError("Use a fresh work_dir with an existing parent outside the installed package")
    return output


def source_hashes():
    """Snapshot bundled code and solver inputs keyed relative to nbody_uldm."""
    paths = list(_PACKAGE.glob("*.py"))
    paths.extend(
        path for path in _SOLVERS.rglob("*")
        if path.is_file() and not any(part.startswith(".") or part == "__pycache__"
                                      for part in path.relative_to(_SOLVERS).parts)
    )
    return {
        path.relative_to(_PACKAGE).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(paths)
    }


def _acquire_lock():
    import fcntl

    uid = os.getuid()
    directory = _LOCK_BASE / f"nbody-uldm-{uid}"
    directory.mkdir(mode=0o700, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != uid or info.st_mode & 0o077:
        raise RuntimeError(f"Expected a private user-owned solver lock directory: {directory}")
    path = directory / "numerical.lock"
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != uid or info.st_mode & 0o077:
            raise RuntimeError(f"Expected a private user-owned solver lock file: {path}")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another guarded nbody_uldm calculation is already running") from exc
        return fd
    except BaseException:
        os.close(fd)
        raise


@contextmanager
def shared_worker_lock():
    """Coordinate a checkout-backed worker with other packaged heavy runs."""
    fd = _acquire_lock()
    try:
        yield
    finally:
        os.close(fd)


class Run:
    """Serialize heavy workers and record resource use and code/input integrity."""

    def __init__(self, output):
        self.output = validate_output(output)

    def __enter__(self):
        if sys.platform != "darwin" and not sys.platform.startswith("linux"):
            raise RuntimeError("The standalone numerical run guard requires macOS or Linux")
        import psutil

        self._lock_fd = _acquire_lock()
        try:
            self._started = time.perf_counter()
            self._process = psutil.Process()
            self._peak = self._process.memory_info().rss
            self.source_hashes = source_hashes()
            self.output = validate_output(self.output)
            self.output.mkdir(exist_ok=False)
            self._write_receipt("source_snapshot.json", self.source_hashes)
            self._check_memory(self._peak)
            self._stop = threading.Event()
            self._thread = threading.Thread(
                target=self._monitor_memory, name="nbody-uldm-rss", daemon=True
            )
            self._thread.start()
        except BaseException:
            os.close(self._lock_fd)
            raise
        return self

    def _write_receipt(self, name, contents):
        (self.output / name).write_text(json.dumps(contents, indent=2) + "\n", encoding="utf-8")

    def _check_memory(self, rss):
        if rss > _MEMORY_LIMIT_BYTES:
            try:
                self._write_receipt("MEMORY_STOP.json", {"rss_bytes": rss})
            finally:
                os._exit(88)

    def _monitor_memory(self):
        while not self._stop.wait(_SAMPLE_INTERVAL_S):
            rss = self._process.memory_info().rss
            self._peak = max(self._peak, rss)
            self._check_memory(rss)

    def __exit__(self, kind, error, trace):
        import resource

        try:
            self._stop.set()
            self._thread.join()
            high_water = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if sys.platform != "darwin":
                high_water *= 1024
            peak = max(high_water, self._peak)
            after = source_hashes()
            integrity = {
                path: self.source_hashes.get(path) == after.get(path)
                for path in sorted(self.source_hashes.keys() | after.keys())
            }
            unchanged = all(integrity.values())
            integrity_error = None if unchanged else "A bundled solver source or input changed during the calculation"
            self._write_receipt("source_integrity.json", integrity)
            self.receipt = {
                "source_hashes_unchanged": unchanged,
                "elapsed_s": time.perf_counter() - self._started,
                "peak_RSS_bytes": peak,
                "peak_RSS_GB": peak / 1e9,
                "serial": True,
                "numerical_threads": 1,
                "memory_stop_GB": _MEMORY_LIMIT_BYTES / 1e9,
                "user_ceiling_GB": 5.0,
                "exception": str(error) if error is not None else integrity_error,
            }
            self._write_receipt("resource.json", self.receipt)
            print(json.dumps(self.receipt), flush=True)
            if integrity_error and error is None:
                raise RuntimeError(integrity_error)
        finally:
            os.close(self._lock_fd)
