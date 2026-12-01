"""Hàng đợi 1 slot luôn giữ frame mới nhất cho ThreadCrowdWorker (chống tích lũy độ trễ)."""
import threading
import time
from queue import Empty
from typing import Any, Optional


class LatestFrameSlot:
    """Single-slot latest-frame buffer: put luôn ghi đè, get luôn trả frame tươi nhất."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._latest: Optional[dict[str, Any]] = None
        self._overwrite_dropped: int = 0
        self._stale_dropped: int = 0

    def put(self, payload: dict[str, Any]) -> None:
        item = dict(payload)
        item.setdefault("captured_at", time.monotonic())
        with self._cond:
            if self._latest is not None:
                self._overwrite_dropped += 1
            self._latest = item
            self._cond.notify()

    put_nowait = put

    def empty(self) -> bool:
        with self._cond:
            return self._latest is None

    def get(self, timeout: float = 0.05, max_age_s: float = 0.0) -> dict[str, Any]:
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._cond:
            while True:
                while self._latest is None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        raise Empty
                    self._cond.wait(timeout=remaining)

                item = self._latest
                self._latest = None
                now = time.monotonic()
                captured_at = float(item.get("captured_at", now))
                if max_age_s > 0.0 and (now - captured_at) > max_age_s:
                    self._stale_dropped += 1
                    continue
                return item

    def pop_drop_counts(self) -> tuple[int, int]:
        """Trả về và đặt lại ``(overwrite_dropped, stale_dropped)``."""
        with self._cond:
            counts = (self._overwrite_dropped, self._stale_dropped)
            self._overwrite_dropped = 0
            self._stale_dropped = 0
            return counts
