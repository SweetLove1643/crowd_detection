"""Unit tests cho DeepStreamMetrics (thuần stdlib, chạy độc lập không cần GPU/pyds/cv2)."""
import importlib.util
import sys
import threading
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_MODULE_PATH = PROJECT_ROOT / "main_app" / "helpers" / "ds_metrics.py"


def _load_ds_metrics():
    spec = importlib.util.spec_from_file_location("ds_metrics_isolated", _MODULE_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ds_metrics_isolated"] = mod
    spec.loader.exec_module(mod)
    return mod


ds_metrics = _load_ds_metrics()
DeepStreamMetrics = ds_metrics.DeepStreamMetrics
DS_METRIC_STAGES = ds_metrics.DS_METRIC_STAGES


class TestDeepStreamMetrics(unittest.TestCase):
    def test_full_pipeline_stage_timings_and_rates(self):
        m = DeepStreamMetrics()
        # Tịnh tiến thời gian giả lập cho 3 frame (camera 0) cách nhau 100ms (10 FPS)
        t0 = 1000.0
        for i in range(3):
            base = t0 + i * 0.100  # 100ms read_gap
            pts = (i + 1) * 100_000_000
            fnum = i + 1
            m.on_decoder_in(0, pts, now=base)
            m.on_decoder_out(0, pts, now=base + 0.004)       # decode = 4ms
            m.on_mux_out(0, fnum, now=base + 0.014)          # mux = 10ms
            m.on_pgie_in(0, fnum, now=base + 0.016)          # q_pgie = 2ms
            m.on_pgie_out(0, fnum, now=base + 0.024)         # infer = 8ms
            m.on_tracker_out(0, fnum, now=base + 0.027)      # track = 3ms
            m.on_probe_out(0, fnum, copy_ms=1.5, now=base + 0.029)  # conv = 2ms, ds_total = 29ms

        # Giả lập pop cửa sổ đúng 1.0 giây sau khi tạo source (window_started_at gần t0 -> test bằng pop trước)
        snap = m.pop_window_snapshot(0, now=t0 + 1.0)
        self.assertIsNotNone(snap)
        self.assertEqual(snap["src_frames"], 3)
        self.assertEqual(snap["dec_frames"], 3)
        self.assertEqual(snap["mux_frames"], 3)
        self.assertEqual(snap["pgie_in_frames"], 3)
        self.assertEqual(snap["probe_frames"], 3)
        self.assertEqual(snap["q_pgie_drop"], 0)
        self.assertEqual(snap["q_main_drop"], 0)

        stages = snap["stages"]
        self.assertAlmostEqual(stages["read_gap"][0], 100.0, places=2)
        self.assertAlmostEqual(stages["decode"][0], 4.0, places=2)
        self.assertAlmostEqual(stages["mux"][0], 10.0, places=2)
        self.assertAlmostEqual(stages["q_pgie"][0], 2.0, places=2)
        self.assertAlmostEqual(stages["infer"][0], 8.0, places=2)
        self.assertAlmostEqual(stages["track"][0], 3.0, places=2)
        self.assertAlmostEqual(stages["conv"][0], 2.0, places=2)
        self.assertAlmostEqual(stages["copy"][0], 1.5, places=2)
        self.assertAlmostEqual(stages["ds_total"][0], 29.0, places=2)

        formatted = DeepStreamMetrics.format_stages(snap)
        for name in DS_METRIC_STAGES:
            self.assertIn(f"{name}=", formatted)

        # Pop lại cửa sổ kế tiếp phải được reset về 0
        snap2 = m.pop_window_snapshot(0, now=t0 + 2.0)
        self.assertEqual(snap2["src_frames"], 0)
        self.assertEqual(snap2["src_fps"], 0.0)
        self.assertIsNone(snap2["stages"]["infer"])

    def test_drop_counts_and_bounded_inflight_memory(self):
        m = DeepStreamMetrics()
        # Tạo 500 frame qua mux nhưng chỉ cho 300 vào pgie và 200 tới probe
        for fnum in range(500):
            base = 2000.0 + fnum * 0.01
            m.on_decoder_in(1, fnum, now=base)
            m.on_decoder_out(1, fnum, now=base + 0.001)
            m.on_mux_out(1, fnum, now=base + 0.002)
            if fnum < 300:
                m.on_pgie_in(1, fnum, now=base + 0.003)
                m.on_pgie_out(1, fnum, now=base + 0.005)
                m.on_tracker_out(1, fnum, now=base + 0.006)
            if fnum < 200:
                m.on_probe_out(1, fnum, copy_ms=0.0, now=base + 0.007)

        src = m._get(1)
        self.assertLessEqual(len(src.mux_out_by_fnum), ds_metrics._MAX_INFLIGHT)
        self.assertLessEqual(len(src.tracker_out_by_fnum), ds_metrics._MAX_INFLIGHT)

        snap = m.pop_window_snapshot(1, now=2006.0)
        self.assertEqual(snap["q_pgie_drop"], 200)
        self.assertEqual(snap["q_main_drop"], 100)

    def test_out_of_order_pts_and_pts_none_fifo_fallback_and_reset(self):
        m = DeepStreamMetrics()
        # Out-of-order PTS (B-frames): decode in PTS 200 rồi 100, decode out PTS 100 rồi 200
        m.on_decoder_in(2, 200, now=10.000)
        m.on_decoder_in(2, 100, now=10.030)
        m.on_decoder_out(2, 100, now=10.035)  # 5ms
        m.on_decoder_out(2, 200, now=10.045)  # 45ms

        # FIFO fallback khi pts=None
        m.on_decoder_in(2, None, now=10.100)
        m.on_decoder_out(2, None, now=10.112)  # 12ms

        snap = m.pop_window_snapshot(2, now=11.0)
        self.assertEqual(snap["dec_frames"], 3)
        self.assertAlmostEqual(snap["stages"]["decode"][0], (5.0 + 45.0 + 12.0) / 3.0, places=2)
        self.assertAlmostEqual(snap["stages"]["decode"][1], 45.0, places=2)

        m.reset_source(2)
        snap_after = m.pop_window_snapshot(2, now=12.0)
        self.assertEqual(snap_after["src_frames"], 0)
        self.assertIsNone(m.pop_window_snapshot(999))

    def test_thread_safety_concurrent_probes(self):
        m = DeepStreamMetrics()
        errors = []

        def producer(sid: int):
            try:
                for i in range(100):
                    t = 100.0 + i * 0.01
                    m.on_decoder_in(sid, i, now=t)
                    m.on_decoder_out(sid, i, now=t + 0.002)
                    m.on_mux_out(sid, i, now=t + 0.004)
                    m.on_pgie_in(sid, i, now=t + 0.005)
                    m.on_pgie_out(sid, i, now=t + 0.008)
                    m.on_tracker_out(sid, i, now=t + 0.009)
                    m.on_probe_out(sid, i, copy_ms=0.2, now=t + 0.010)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=producer, args=(sid,)) for sid in (0, 1, 2)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=5.0)

        self.assertEqual(errors, [])
        for sid in (0, 1, 2):
            snap = m.pop_window_snapshot(sid)
            self.assertEqual(snap["probe_frames"], 100)


if __name__ == "__main__":
    unittest.main(verbosity=2)
