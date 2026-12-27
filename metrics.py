"""Cognivault AI - Latency and RAM usage monitoring utilities using psutil.

Measures real local memory consumption (RSS) for:
- The current Python process running Cognivault AI
- Local Ollama server processes (if visible in the OS process table)

All values are measured directly at runtime — never estimated or fabricated.
"""

from __future__ import annotations

from contextlib import contextmanager
import os
import threading
import time
from typing import Any, Iterator

import psutil

BYTES_PER_MB = 1024.0 * 1024.0
OLLAMA_PROCESS_KEYWORDS = ("ollama", "ollama_llama_server")


def get_process_rss_mb(pid: int | None = None) -> float:
    """Return Resident Set Size (RSS) in MB for the given PID (default: current process)."""
    proc = psutil.Process(pid or os.getpid())
    return proc.memory_info().rss / BYTES_PER_MB


def get_ollama_rss_mb() -> float:
    """Return combined RSS in MB of running local Ollama processes (0.0 if none visible)."""
    total_bytes = 0
    for proc in psutil.process_iter(attrs=["name"]):
        try:
            name = (proc.info.get("name") or "").lower()
            if any(keyword in name for keyword in OLLAMA_PROCESS_KEYWORDS):
                total_bytes += proc.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return total_bytes / BYTES_PER_MB


def snapshot_memory_mb() -> dict[str, float]:
    """Take a single real-time RAM snapshot in MB."""
    python_mb = get_process_rss_mb()
    ollama_mb = get_ollama_rss_mb()
    return {
        "python_rss_mb": round(python_mb, 2),
        "ollama_rss_mb": round(ollama_mb, 2),
        "total_rss_mb": round(python_mb + ollama_mb, 2),
    }


class PeakMemoryMonitor:
    """Background sampler tracking peak Python, Ollama, and combined RSS memory."""

    def __init__(self, sample_interval_seconds: float = 0.25) -> None:
        self.sample_interval_seconds = max(0.05, sample_interval_seconds)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_python_rss_mb = 0.0
        self.peak_ollama_rss_mb = 0.0
        self.peak_total_rss_mb = 0.0
        self.start_time = 0.0
        self.elapsed_seconds = 0.0

    def _record_once(self) -> None:
        snap = snapshot_memory_mb()
        self.peak_python_rss_mb = max(self.peak_python_rss_mb, snap["python_rss_mb"])
        self.peak_ollama_rss_mb = max(self.peak_ollama_rss_mb, snap["ollama_rss_mb"])
        self.peak_total_rss_mb = max(self.peak_total_rss_mb, snap["total_rss_mb"])

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            self._record_once()
            self._stop_event.wait(self.sample_interval_seconds)

    def start(self) -> None:
        self.start_time = time.perf_counter()
        self._record_once()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, float]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._record_once()
        self.elapsed_seconds = time.perf_counter() - self.start_time
        return self.summary()

    def summary(self) -> dict[str, float]:
        return {
            "peak_python_rss_mb": round(self.peak_python_rss_mb, 2),
            "peak_ollama_rss_mb": round(self.peak_ollama_rss_mb, 2),
            "peak_total_rss_mb": round(self.peak_total_rss_mb, 2),
            "elapsed_seconds": round(self.elapsed_seconds, 3),
        }


@contextmanager
def measure_peak_ram(sample_interval_seconds: float = 0.25) -> Iterator[PeakMemoryMonitor]:
    """Context manager measuring peak RSS memory while a block executes."""
    monitor = PeakMemoryMonitor(sample_interval_seconds=sample_interval_seconds)
    monitor.start()
    try:
        yield monitor
    finally:
        monitor.stop()
