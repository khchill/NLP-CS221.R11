"""Token, API-call, latency, and disk-storage tracking utilities for RQ3 benchmarks (Tables 3, 5, 6, 7)."""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator


@dataclass
class UsageStats:
    api_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    elapsed_sec: float = 0.0
    errors: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MetricsTracker:
    """Thread-safe accumulator for LLM API usage across indexing, retrieval, and evaluation."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stats = UsageStats()

    def reset(self) -> None:
        with self._lock:
            self._stats = UsageStats()

    def record(
        self,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        calls: int = 1,
        error: bool = False,
    ) -> None:
        with self._lock:
            self._stats.api_calls += calls
            self._stats.prompt_tokens += int(prompt_tokens or 0)
            self._stats.completion_tokens += int(completion_tokens or 0)
            self._stats.total_tokens = (
                self._stats.prompt_tokens + self._stats.completion_tokens
            )
            if error:
                self._stats.errors += 1

    def snapshot(self) -> UsageStats:
        with self._lock:
            return UsageStats(
                api_calls=self._stats.api_calls,
                prompt_tokens=self._stats.prompt_tokens,
                completion_tokens=self._stats.completion_tokens,
                total_tokens=self._stats.total_tokens,
                elapsed_sec=self._stats.elapsed_sec,
                errors=self._stats.errors,
            )

    @contextmanager
    def measure_span(self) -> Iterator[UsageStats]:
        """Measure delta token/call/time usage inside a `with` block."""
        start_snap = self.snapshot()
        t0 = time.perf_counter()
        delta = UsageStats()
        try:
            yield delta
        finally:
            t1 = time.perf_counter()
            end_snap = self.snapshot()
            delta.api_calls = end_snap.api_calls - start_snap.api_calls
            delta.prompt_tokens = end_snap.prompt_tokens - start_snap.prompt_tokens
            delta.completion_tokens = (
                end_snap.completion_tokens - start_snap.completion_tokens
            )
            delta.total_tokens = end_snap.total_tokens - start_snap.total_tokens
            delta.errors = end_snap.errors - start_snap.errors
            delta.elapsed_sec = round(t1 - t0, 4)


# Global singleton trackers for RAG LLM and Judge LLM
RAG_TRACKER = MetricsTracker()
JUDGE_TRACKER = MetricsTracker()


def get_dir_size_mb(path: str | Path) -> float:
    """Return total recursive storage usage of a directory in megabytes (Table 7)."""
    total_bytes = 0
    root = Path(path)
    if not root.exists():
        return 0.0
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            fpath = os.path.join(dirpath, fname)
            if os.path.isfile(fpath):
                total_bytes += os.path.getsize(fpath)
    return round(total_bytes / (1024 * 1024), 3)


def save_json(data: Any, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
