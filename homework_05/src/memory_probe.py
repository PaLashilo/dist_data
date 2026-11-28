"""Пик RSS процесса Python вместе с дочерней JVM Spark."""

from __future__ import annotations

import os
import threading

import psutil


def rss_bytes() -> int:
    process = psutil.Process(os.getpid())
    total = process.memory_info().rss
    for child in process.children(recursive=True):
        try:
            total += child.memory_info().rss
        except psutil.Error:
            continue
    return total


class PeakMemory:
    """Пока блок выполняется, фоновый поток запоминает максимальный RSS."""

    def __init__(self) -> None:
        self.peak = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "PeakMemory":
        self.peak = rss_bytes()
        self._thread = threading.Thread(target=self._loop, name="peak-rss", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self.peak = max(self.peak, rss_bytes())

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, rss_bytes())
            if self._stop.wait(0.25):
                break

    @property
    def peak_mb(self) -> float:
        return self.peak / (1024 * 1024)
