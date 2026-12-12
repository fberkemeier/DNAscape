"""Memory safety budgets for the app and stricter hosted resource limits.

Estimates are checked before allocation and cooperative checkpoints protect
growing jobs. This is a safety margin, not a replacement for OS isolation.
"""

from __future__ import annotations

import math
import os
import tempfile
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from threading import RLock, local

MIB = 1024**2
LOCAL_SETUP_URL = "https://github.com/fberkemeier/DNAscape#run-the-dnascape-app"
_LOCK = RLock()
_STATE = local()
_LOCAL_SCOPE = ContextVar("dnascape_local_memory", default=None)
_local_memory_provider = None
_MEMORY_LOCK = RLock()
_local_sample = None
_local_process_tree = None


@dataclass(frozen=True)
class MemoryPolicy:
    automatic: bool = True
    limit_gib: float = 4.0
    root_pid: int | None = None


def set_local_memory_provider(provider):
    """Let the app resolve its client without importing NiceGUI here."""
    global _local_memory_provider
    _local_memory_provider = provider


@contextmanager
def local_memory_scope(policy):
    """Carry a detached memory preference into a worker thread or process."""
    previous = _LOCAL_SCOPE.get()
    if policy is not None and policy.root_pid is None and previous is not None:
        policy = MemoryPolicy(policy.automatic, policy.limit_gib, previous.root_pid)
    token = _LOCAL_SCOPE.set(policy)
    try:
        yield
    finally:
        _LOCAL_SCOPE.reset(token)


def _local_policy():
    policy = _LOCAL_SCOPE.get()
    if policy is None and _local_memory_provider is not None:
        policy = _local_memory_provider()
    return policy


def _read_local_memory(root_pid=None, *, fresh=False):
    """Sample RAM/RSS often, without repeatedly enumerating the process table."""
    global _local_sample, _local_process_tree
    now, caller_pid = time.monotonic(), os.getpid()
    pid = int(root_pid or caller_pid)
    with _MEMORY_LOCK:
        if not fresh and _local_sample is not None:
            sample_pid, sample_caller, stamp, reading = _local_sample
            if sample_pid == pid and sample_caller == caller_pid and now - stamp < .1:
                return reading
        try:
            import psutil
        except ImportError:
            return None
        try:
            ram = psutil.virtual_memory()
            tree = _local_process_tree
            # Discovering descendants scans the system process table on Windows.
            # Reuse handles for one second, but refresh their RSS every 100 ms.
            # A forced read at operation admission always discovers new workers.
            discover = (fresh or tree is None or tree[0] != pid
                        or tree[1] != caller_pid or now - tree[2] >= 1.)
            if tree is None or tree[0] != pid or tree[1] != caller_pid:
                process = psutil.Process(pid)
                discover = True
            else:
                process = tree[3]
                # psutil identity checks include creation time, so PID reuse must
                # not leave us reading an unrelated process through an old handle.
                if not process.is_running():
                    process = psutil.Process(pid)
                    discover = True
            children = list(process.children(recursive=True) if discover else tree[4])
            # A newly started calculation worker must count its own RSS even
            # before the parent's next discovery. Also avoid inherited samples
            # and process handles after fork by keying both caches by caller PID.
            if caller_pid != pid and not any(child.pid == caller_pid and child.is_running()
                                              for child in children):
                children.append(psutil.Process(caller_pid))
            used = process.memory_info().rss
            live_children = []
            seen = {pid}
            for child in children:
                if child.pid in seen:
                    continue
                try:
                    if not child.is_running():
                        continue
                    used += child.memory_info().rss
                except psutil.NoSuchProcess:
                    continue
                except psutil.AccessDenied:
                    # Keep the handle so a temporary access failure is retried.
                    pass
                live_children.append(child)
                seen.add(child.pid)
            stamp = now if discover else tree[2]
            _local_process_tree = (pid, caller_pid, stamp, process, tuple(live_children))
            reading = (int(ram.total), int(ram.available), int(used))
        except (psutil.Error, OSError):
            return None
        _local_sample = (pid, caller_pid, now, reading)
        return reading


class HostedResourceError(ValueError):
    """A hosted job was declined or stopped before exhausting its budget."""


class LocalResourceError(ValueError):
    """An app job would exceed its memory budget or safe system headroom."""


def hosted() -> bool:
    return os.environ.get("RENDER", "").strip().lower() == "true"


def ensure_single_source(count, label="This input"):
    """Keep hosted jobs to one dataset, before preparing batch arrays."""
    if hosted() and count > 1:
        raise HostedResourceError(
            f"Online input limit: {label} accepts one constant or profile per run on Render. "
            "Choose one item, or run DNAscape locally for multiple constants, profiles "
            "and batch comparisons."
        )


def _read_number(path):
    try:
        value = int(Path(path).read_text().strip())
        return value if 0 < value < 2**60 else None
    except (OSError, ValueError):
        return None


def _cgroup_pairs():
    # Include nested cgroups on hosts without a private cgroup namespace.
    roots = [("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
             ("/sys/fs/cgroup/memory/memory.limit_in_bytes",
              "/sys/fs/cgroup/memory/memory.usage_in_bytes")]
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            _, controllers, relative = line.split(":", 2)
            base = Path("/sys/fs/cgroup")
            if "memory" in controllers.split(","):
                base /= "memory"
                names = ("memory.limit_in_bytes", "memory.usage_in_bytes")
            elif controllers == "":
                names = ("memory.max", "memory.current")
            else:
                continue
            # Reject '..' from the kernel path before joining.
            if ".." not in Path(relative).parts:
                base /= relative.lstrip("/")
                roots.append(tuple(str(base / name) for name in names))
    except (OSError, ValueError):
        pass
    return roots


@dataclass(frozen=True)
class MemoryStatus:
    limit: int
    used: int
    reserve: int
    system_available: int | None = None
    system_free: int | None = None
    system_reserve: int = 0

    @property
    def budget_available(self):
        return max(0, self.limit - self.used - self.reserve)

    @property
    def available(self):
        remaining = self.budget_available
        if self.system_available is not None:
            remaining = min(remaining, self.system_available)
        return max(0, remaining)


def local_memory_status(policy: MemoryPolicy) -> MemoryStatus | None:
    reading = _read_local_memory(policy.root_pid)
    if reading is None:
        return None
    total, free, used = reading
    requested = total // 2 if policy.automatic else int(policy.limit_gib * 1024**3)
    limit = max(1, min(total, requested))
    reserve = min(256 * MIB, limit // 16)
    normal_reserve = min(512 * MIB, max(64 * MIB, total // 32))
    # Scale the soft OS margin to the RAM available now. A fixed margin based
    # only on total RAM can exceed all free memory and stop even disk-backed,
    # row-wise work at a zero-allocation checkpoint. Keep a hard minimum so
    # real system pressure still stops work before exhausting physical RAM.
    system_reserve = min(normal_reserve, max(64 * MIB, free // 4))
    return MemoryStatus(limit, used, reserve, max(0, free - system_reserve), free, system_reserve)


def memory_status() -> MemoryStatus | None:
    if not hosted():
        policy = _local_policy()
        return None if policy is None else local_memory_status(policy)
    measurements = []
    for limit_path, usage_path in _cgroup_pairs():
        limit, used = _read_number(limit_path), _read_number(usage_path)
        if limit is not None:
            measurements.append((limit, used))
    limit, used = min(measurements, default=(512 * MIB, None), key=lambda x: x[0])
    # An explicit budget can lower the detected limit, never raise it.
    try:
        configured = float(os.environ.get("DNASCAPE_MEMORY_LIMIT_MB", "nan"))
        if math.isfinite(configured) and configured > 0:
            limit = min(limit, int(configured * MIB))
    except ValueError:
        pass
    if used is None:
        try:
            used = int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError, IndexError, AttributeError):
            # Conservative fallback when neither container nor process usage
            # is readable. Do not pretend the web app consumes no memory.
            used = limit // 2
    return MemoryStatus(limit, used, min(limit // 3, max(64 * MIB, limit // 6)))


def resource_message(label="This job", *, status=None, additional_bytes=0):
    """Keep notifications focused on the issue and practical next steps."""
    if hosted():
        return ("Online memory limit: Not enough memory. Use a smaller region, "
                "larger bin size or fewer outputs, or run DNAscape locally.")
    status = memory_status() if status is None else status
    if status is not None:
        needed = max(0, int(additional_bytes))
        system_limited = (status.system_available is not None
                          and status.system_available <= max(status.budget_available, needed))
        if not system_limited:
            return ("The app's RAM budget is too low. Increase Maximum RAM in "
                    "Settings > Memory, or use a smaller region or larger bin size.")
        if status.budget_available <= needed:
            return ("Not enough available RAM. Close other applications and increase "
                    "Maximum RAM in Settings > Memory, or use a smaller region or larger bin size.")
    return ("Not enough available RAM. Close other applications, "
            "or use a smaller region or larger bin size.")


def ensure_capacity(additional_bytes=0, label="This job"):
    status = memory_status()
    if status is not None and max(0, int(additional_bytes)) >= status.available:
        error = HostedResourceError if hosted() else LocalResourceError
        raise error(resource_message(label, status=status, additional_bytes=additional_bytes))


def checkpoint():
    if not hosted() and _local_policy() is None:
        return
    now = time.monotonic()
    if now - getattr(_STATE, "checked", 0.0) >= .1:
        _STATE.checked = now
        ensure_capacity(label="The running job")


def working_bytes(maximum=32 * MIB):
    status = memory_status()
    return maximum if status is None else max(0, min(maximum, status.available // 3))


def upload_limit():
    # Keep the hosted 16 MiB upload restriction out of local workflows.
    if not hosted():
        return None
    status = memory_status()
    return None if status is None else max(1, min(16 * MIB, status.available // 8))


@contextmanager
def operation(label):
    if not hosted():
        if _local_policy() is None:
            yield
            return
        _read_local_memory(_local_policy().root_pid, fresh=True)
        ensure_capacity(label=label)
        try:
            yield
        except MemoryError as exc:
            raise LocalResourceError(resource_message(label)) from exc
        return
    if not _LOCK.acquire(blocking=False):
        raise HostedResourceError("Online app busy: another data or calculation job is running. "
                                  "Try again when it finishes, or run DNAscape locally.")
    handle = None
    depth = getattr(_STATE, "depth", 0)
    try:
        if depth == 0 and os.name == "posix":
            import fcntl
            handle = open(Path(tempfile.gettempdir()) / "dnascape-hosted-job.lock", "a+b")
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise HostedResourceError("Online app busy: another data or calculation job "
                                          "is running. Try again when it finishes.") from exc
        _STATE.depth = depth + 1
        ensure_capacity(label=label)
        yield
        ensure_capacity(label=label)
    except MemoryError as exc:
        raise HostedResourceError(resource_message(label)) from exc
    finally:
        _STATE.depth = depth
        if handle is not None:
            handle.close()
        _LOCK.release()


def hosted_operation(label):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            with operation(label):
                try:
                    return function(*args, **kwargs)
                except HostedResourceError:
                    raise
                except ValueError as exc:
                    if hosted() and any(word in str(exc).lower() for word in (
                        "memory limit", "too large", "preallocate", "larger than", "safe inspection limit",
                    )):
                        raise HostedResourceError(resource_message(label)) from exc
                    raise
        return wrapped
    return decorate
