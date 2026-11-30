"""Đo thời gian xử lý và lưu lượng từng công đoạn DeepStream theo từng camera.

Thuần Python stdlib (không phụ thuộc pyds / GStreamer) để có thể unit test độc lập.
"""
import threading
import time
from collections import OrderedDict, deque
from typing import Any, Optional

DS_METRIC_STAGES = (
    "read_gap",
    "decode",
    "mux",
    "q_pgie",
    "infer",
    "track",
    "conv",
    "copy",
    "ds_total",
)

_MAX_INFLIGHT = 64
_MAX_DECODE_MS = 2000.0
_MAX_STAGE_MS = 5000.0


def _put_bounded(od: OrderedDict, key: int, value: Any, maxlen: int = _MAX_INFLIGHT) -> None:
    if key in od:
        od.move_to_end(key)
    od[key] = value
    while len(od) > maxlen:
        od.popitem(last=False)


class _StageAcc:
    __slots__ = ("total_ms", "max_ms", "count")

    def __init__(self) -> None:
        self.total_ms: float = 0.0
        self.max_ms: float = 0.0
        self.count: int = 0

    def add(self, ms: float) -> None:
        self.total_ms += ms
        if ms > self.max_ms:
            self.max_ms = ms
        self.count += 1

    def reset(self) -> None:
        self.total_ms = 0.0
        self.max_ms = 0.0
        self.count = 0


class _SourceMetrics:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.window_started_at: float = time.monotonic()
        self.src_frames: int = 0
        self.dec_frames: int = 0
        self.mux_frames: int = 0
        self.pgie_in_frames: int = 0
        self.probe_frames: int = 0
        self.stages: dict[str, _StageAcc] = {name: _StageAcc() for name in DS_METRIC_STAGES}
        self._init_inflight()

    def _init_inflight(self) -> None:
        self.last_rx_at: Optional[float] = None
        self.dec_in_by_pts: OrderedDict[int, float] = OrderedDict()
        self.dec_in_fifo: deque[float] = deque(maxlen=16)
        self.mux_in_fifo: deque[tuple[float, Optional[float]]] = deque(maxlen=16)
        self.mux_out_by_fnum: OrderedDict[int, tuple[float, Optional[float]]] = OrderedDict()
        self.pgie_in_by_fnum: OrderedDict[int, tuple[float, Optional[float]]] = OrderedDict()
        self.pgie_out_by_fnum: OrderedDict[int, tuple[float, Optional[float]]] = OrderedDict()
        self.tracker_out_by_fnum: OrderedDict[int, tuple[float, Optional[float]]] = OrderedDict()

    def reset_all(self, now: float) -> None:
        self.window_started_at = now
        self.src_frames = 0
        self.dec_frames = 0
        self.mux_frames = 0
        self.pgie_in_frames = 0
        self.probe_frames = 0
        for acc in self.stages.values():
            acc.reset()
        self._init_inflight()


class DeepStreamMetrics:
    """Thu thập latency & FPS cho từng camera qua các probe DeepStream."""

    def __init__(self) -> None:
        self._sources_lock = threading.Lock()
        self._sources: dict[int, _SourceMetrics] = {}

    def _get(self, source_id: int) -> _SourceMetrics:
        with self._sources_lock:
            src = self._sources.get(source_id)
            if src is None:
                src = _SourceMetrics()
                self._sources[source_id] = src
            return src

    def reset_source(self, source_id: int) -> None:
        now = time.monotonic()
        with self._sources_lock:
            src = self._sources.get(source_id)
        if src is None:
            return
        with src.lock:
            src.reset_all(now)

    def on_decoder_in(
        self,
        source_id: int,
        pts: Optional[int],
        now: Optional[float] = None,
    ) -> None:
        t = time.monotonic() if now is None else now
        s = self._get(source_id)
        with s.lock:
            s.src_frames += 1
            if s.last_rx_at is not None:
                gap_ms = (t - s.last_rx_at) * 1000.0
                if 0.0 <= gap_ms <= _MAX_STAGE_MS:
                    s.stages["read_gap"].add(gap_ms)
            s.last_rx_at = t
            if pts is not None:
                _put_bounded(s.dec_in_by_pts, int(pts), t)
            else:
                s.dec_in_fifo.append(t)

    def on_decoder_out(
        self,
        source_id: int,
        pts: Optional[int],
        now: Optional[float] = None,
    ) -> None:
        t = time.monotonic() if now is None else now
        s = self._get(source_id)
        with s.lock:
            s.dec_frames += 1
            t_dec_in: Optional[float] = None
            if pts is not None:
                t_dec_in = s.dec_in_by_pts.pop(int(pts), None)
            elif s.dec_in_fifo:
                t_dec_in = s.dec_in_fifo.popleft()

            if t_dec_in is not None:
                dt = (t - t_dec_in) * 1000.0
                if 0.0 <= dt <= _MAX_DECODE_MS:
                    s.stages["decode"].add(dt)
            s.mux_in_fifo.append((t, t_dec_in))

    def on_mux_out(
        self,
        source_id: int,
        frame_num: int,
        now: Optional[float] = None,
    ) -> None:
        t = time.monotonic() if now is None else now
        s = self._get(source_id)
        with s.lock:
            s.mux_frames += 1
            t_mux_in, t_dec_in = s.mux_in_fifo.popleft() if s.mux_in_fifo else (None, None)
            if t_mux_in is not None:
                dt = (t - t_mux_in) * 1000.0
                if 0.0 <= dt <= _MAX_STAGE_MS:
                    s.stages["mux"].add(dt)
            t_origin = t_dec_in if t_dec_in is not None else t_mux_in
            _put_bounded(s.mux_out_by_fnum, int(frame_num), (t, t_origin))

    def on_pgie_in(
        self,
        source_id: int,
        frame_num: int,
        now: Optional[float] = None,
    ) -> None:
        t = time.monotonic() if now is None else now
        s = self._get(source_id)
        with s.lock:
            s.pgie_in_frames += 1
            entry = s.mux_out_by_fnum.pop(int(frame_num), None)
            if entry is not None:
                t_mux_out, t_origin = entry
                dt = (t - t_mux_out) * 1000.0
                if 0.0 <= dt <= _MAX_STAGE_MS:
                    s.stages["q_pgie"].add(dt)
            else:
                t_origin = None
            _put_bounded(s.pgie_in_by_fnum, int(frame_num), (t, t_origin))

    def on_pgie_out(
        self,
        source_id: int,
        frame_num: int,
        now: Optional[float] = None,
    ) -> None:
        t = time.monotonic() if now is None else now
        s = self._get(source_id)
        with s.lock:
            entry = s.pgie_in_by_fnum.pop(int(frame_num), None)
            if entry is not None:
                t_pgie_in, t_origin = entry
                dt = (t - t_pgie_in) * 1000.0
                if 0.0 <= dt <= _MAX_STAGE_MS:
                    s.stages["infer"].add(dt)
            else:
                t_origin = None
            _put_bounded(s.pgie_out_by_fnum, int(frame_num), (t, t_origin))

    def on_tracker_out(
        self,
        source_id: int,
        frame_num: int,
        now: Optional[float] = None,
    ) -> None:
        t = time.monotonic() if now is None else now
        s = self._get(source_id)
        with s.lock:
            entry = s.pgie_out_by_fnum.pop(int(frame_num), None)
            if entry is not None:
                t_pgie_out, t_origin = entry
                dt = (t - t_pgie_out) * 1000.0
                if 0.0 <= dt <= _MAX_STAGE_MS:
                    s.stages["track"].add(dt)
            else:
                t_origin = None
            _put_bounded(s.tracker_out_by_fnum, int(frame_num), (t, t_origin))

    def on_probe_out(
        self,
        source_id: int,
        frame_num: int,
        copy_ms: float = 0.0,
        now: Optional[float] = None,
    ) -> None:
        t = time.monotonic() if now is None else now
        s = self._get(source_id)
        with s.lock:
            s.probe_frames += 1
            entry = s.tracker_out_by_fnum.pop(int(frame_num), None)
            if entry is not None:
                t_trk_out, t_origin = entry
                dt = (t - t_trk_out) * 1000.0
                if 0.0 <= dt <= _MAX_STAGE_MS:
                    s.stages["conv"].add(dt)
            else:
                t_origin = None

            s.stages["copy"].add(max(0.0, float(copy_ms)))
            if t_origin is not None:
                tot = (t - t_origin) * 1000.0
                if 0.0 <= tot <= _MAX_STAGE_MS:
                    s.stages["ds_total"].add(tot)

    def pop_window_snapshot(
        self,
        source_id: int,
        now: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        with self._sources_lock:
            s = self._sources.get(source_id)
        if s is None:
            return None
        t = time.monotonic() if now is None else now
        with s.lock:
            elapsed = max(1e-6, t - s.window_started_at)
            snapshot: dict[str, Any] = {
                "elapsed": elapsed,
                "src_frames": s.src_frames,
                "dec_frames": s.dec_frames,
                "mux_frames": s.mux_frames,
                "pgie_in_frames": s.pgie_in_frames,
                "probe_frames": s.probe_frames,
                "src_fps": s.src_frames / elapsed,
                "dec_fps": s.dec_frames / elapsed,
                "mux_fps": s.mux_frames / elapsed,
                "q_pgie_drop": max(0, s.mux_frames - s.pgie_in_frames),
                "q_main_drop": max(0, s.pgie_in_frames - s.probe_frames),
                "stages": {
                    name: (acc.total_ms / acc.count, acc.max_ms) if acc.count > 0 else None
                    for name, acc in s.stages.items()
                },
            }
            s.window_started_at = t
            s.src_frames = 0
            s.dec_frames = 0
            s.mux_frames = 0
            s.pgie_in_frames = 0
            s.probe_frames = 0
            for acc in s.stages.values():
                acc.reset()
            return snapshot

    @staticmethod
    def format_stages(snapshot: dict[str, Any]) -> str:
        stages = snapshot.get("stages") or {}
        parts = []
        for name in DS_METRIC_STAGES:
            val = stages.get(name)
            if val is not None:
                parts.append(f"{name}={val[0]:.1f}/{val[1]:.1f}ms")
            else:
                parts.append(f"{name}=n/a")
        return " ".join(parts)
