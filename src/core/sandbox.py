"""Isolated async Python code execution with CPU, memory, and wall-clock quotas."""

from __future__ import annotations

import asyncio
import os
import signal
import sys
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SandboxLimits:
    """Resource quotas applied to the sandboxed process.

    Attributes:
        cpu_seconds: Wall-clock budget before the process group is killed.
        memory_mb: Address-space limit (``RLIMIT_AS``); best-effort on macOS.
        fsize_mb: Maximum size of files the child may create.
        grace_seconds: Slack added on top of ``cpu_seconds`` for the watchdog so
            that a child finishing just at its CPU limit is not spuriously killed.
    """

    cpu_seconds: float = 5.0
    memory_mb: int = 256
    fsize_mb: int = 1
    grace_seconds: float = 1.0

    def __post_init__(self) -> None:
        if self.cpu_seconds <= 0:
            raise ValueError(f"cpu_seconds must be positive, got {self.cpu_seconds}")
        if self.memory_mb <= 0:
            raise ValueError(f"memory_mb must be positive, got {self.memory_mb}")
        if self.fsize_mb <= 0:
            raise ValueError(f"fsize_mb must be positive, got {self.fsize_mb}")
        if self.grace_seconds < 0:
            raise ValueError(f"grace_seconds must be non-negative, got {self.grace_seconds}")

    @property
    def watchdog_seconds(self) -> float:
        return self.cpu_seconds + self.grace_seconds


@dataclass(frozen=True, slots=True)
class SandboxResult:
    """Outcome of a sandboxed execution."""

    stdout: str
    stderr: str
    returncode: int | None
    timed_out: bool
    killed_by_signal: bool
    duration_ms: float

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out and not self.killed_by_signal


def _build_preexec(limits: SandboxLimits) -> Callable[[], None] | None:
    """Return a ``preexec_fn`` installing rlimits, or ``None`` off-POSIX.

    Each limit is applied independently and skipped when the platform refuses
    it (e.g. ``RLIMIT_AS`` raises ``EINVAL`` on some macOS versions); supported
    quotas -- notably all of them on Linux -- remain strictly enforced.
    """
    if os.name != "posix":
        return None

    import resource

    def apply_limit(kind: int, soft: int, hard: int) -> None:  # pragma: no cover - forked child
        with suppress(OSError, ValueError):
            resource.setrlimit(kind, (soft, hard))

    def apply_limits() -> None:  # pragma: no cover - executes inside forked child
        cpu = int(limits.cpu_seconds)
        address_space = limits.memory_mb * 1024 * 1024
        file_size = limits.fsize_mb * 1024 * 1024
        apply_limit(resource.RLIMIT_CPU, cpu, cpu + 1)
        apply_limit(resource.RLIMIT_AS, address_space, address_space)
        apply_limit(resource.RLIMIT_FSIZE, file_size, file_size)
        apply_limit(resource.RLIMIT_CORE, 0, 0)

    return apply_limits


def _kill_process_group(proc: asyncio.subprocess.Process) -> None:
    """Forcefully terminate the child and everything it spawned."""
    if os.name == "posix":
        with suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    with suppress(ProcessLookupError):
        proc.kill()


async def run_python(
    source: str,
    *,
    stdin_data: str = "",
    limits: SandboxLimits | None = None,
    executable: str = sys.executable,
) -> SandboxResult:
    """Execute ``source`` in an isolated interpreter subprocess.

    The child runs in isolated mode (``python -I``), in its own process group,
    under the rlimits described by :class:`SandboxLimits`. A watchdog kills the
    entire process group with ``SIGKILL`` once ``watchdog_seconds`` elapse.

    Args:
        source: Python source code to execute.
        stdin_data: Text forwarded to the child's stdin.
        limits: Resource quotas; defaults to :class:`SandboxLimits`.
        executable: Interpreter to launch.

    Returns:
        A :class:`SandboxResult` capturing output, exit status, and timing.
    """
    resolved_limits = limits or SandboxLimits()
    argv = [executable, "-I", "-c", source]

    popen_kwargs: dict[str, object] = {
        "stdout": asyncio.subprocess.PIPE,
        "stderr": asyncio.subprocess.PIPE,
        "stdin": asyncio.subprocess.PIPE,
    }
    preexec = _build_preexec(resolved_limits)
    if preexec is not None:
        popen_kwargs["preexec_fn"] = preexec
        popen_kwargs["start_new_session"] = True

    proc = await asyncio.create_subprocess_exec(*argv, **popen_kwargs)  # type: ignore[arg-type]
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

    started = time.perf_counter()
    communicate = asyncio.ensure_future(
        proc.communicate(stdin_data.encode("utf-8", errors="replace"))
    )
    done, _pending = await asyncio.wait({communicate}, timeout=resolved_limits.watchdog_seconds)

    timed_out = communicate not in done
    if timed_out:
        _kill_process_group(proc)
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                communicate, timeout=resolved_limits.grace_seconds + 5.0
            )
        except TimeoutError:  # pragma: no cover - defensive; SIGKILL closes pipes
            stdout_bytes, stderr_bytes = b"", b""
    else:
        stdout_bytes, stderr_bytes = communicate.result()

    duration_ms = (time.perf_counter() - started) * 1000.0
    returncode = proc.returncode
    killed_by_signal = returncode is not None and returncode < 0 and -returncode == signal.SIGKILL

    return SandboxResult(
        stdout=stdout_bytes.decode("utf-8", errors="replace"),
        stderr=stderr_bytes.decode("utf-8", errors="replace"),
        returncode=returncode,
        timed_out=timed_out,
        killed_by_signal=killed_by_signal,
        duration_ms=duration_ms,
    )


def run_python_sync(
    source: str,
    *,
    stdin_data: str = "",
    limits: SandboxLimits | None = None,
    executable: str = sys.executable,
) -> SandboxResult:
    """Blocking wrapper around :func:`run_python` for scripts and notebooks."""
    return asyncio.run(
        run_python(source, stdin_data=stdin_data, limits=limits, executable=executable)
    )


__all__ = ["SandboxLimits", "SandboxResult", "run_python", "run_python_sync"]
