"""Unit tests & integration tests chạy trên Windows (không cần GPU/pyds/GStreamer)."""
import os
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from queue import Empty
from unittest.mock import MagicMock, patch

import dotenv
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _install_qt_stub_if_missing() -> None:
    """Stub tối thiểu PyQt5.QtCore khi chạy test trên Windows chưa cài PyQt5."""
    try:
        import PyQt5.QtCore  # noqa: F401
        return
    except ImportError:
        pass

    pyqt5 = types.ModuleType("PyQt5")
    qtcore = types.ModuleType("PyQt5.QtCore")

    class _Qt:
        DirectConnection = 1

    class _QObject:
        def __init__(self, parent=None):
            self._parent = parent

    class _BoundSignal:
        def __init__(self):
            self._slots = []

        def connect(self, fn, *_args):
            self._slots.append(fn)

        def emit(self, *args):
            for fn in list(self._slots):
                fn(*args)

    class _SignalDescriptor:
        def __init__(self, *_types):
            self._attr = None

        def __set_name__(self, owner, name):
            self._attr = f"__sig_{name}"

        def __get__(self, instance, owner=None):
            if instance is None:
                return self
            sig = instance.__dict__.get(self._attr)
            if sig is None:
                sig = _BoundSignal()
                instance.__dict__[self._attr] = sig
            return sig

    class _QThread(_QObject):
        def __init__(self, parent=None):
            super().__init__(parent)
            self._thread = None

        def start(self):
            self._thread = threading.Thread(target=self.run, daemon=True)
            self._thread.start()

        def run(self):
            pass

        def wait(self, timeout_ms=5000):
            if self._thread is not None:
                self._thread.join(timeout=timeout_ms / 1000.0)

    qtcore.Qt = _Qt
    qtcore.QObject = _QObject
    qtcore.QThread = _QThread
    qtcore.pyqtSignal = _SignalDescriptor
    pyqt5.QtCore = qtcore
    sys.modules["PyQt5"] = pyqt5
    sys.modules["PyQt5.QtCore"] = qtcore


_install_qt_stub_if_missing()

from main_app.core import (  # noqa: E402
    CrowdPersistence,
    ProximityEvaluator,
    annotate_crowd_frame,
    build_bbox_detections,
    crowd_severity,
)
from main_app.helpers.frame_slot import LatestFrameSlot  # noqa: E402
from main_app.models import CameraConfig, mainConfig, paramConfig  # noqa: E402
from main_app.models.param_config import load_param_config, validate_param_config  # noqa: E402
from main_app.services.s3_storage import (  # noqa: E402
    _get_s3_client,
    reset_s3_client,
    upload_snapshot_detailed,
)
from main_app.services.vms_mqtt import CameraManager  # noqa: E402
from main_app.threads.thread_crowd_event import ThreadCrowdEvent  # noqa: E402
from main_app.threads.thread_crowd_worker import ThreadCrowdWorker  # noqa: E402


class TestProximityEvaluator(unittest.TestCase):
    def test_clusters_and_y_scale(self):
        ev = ProximityEvaluator(alpha=1.5, length_mode="max", y_scale=2.0)
        # 3 người đứng sát nhau ở bên trái, 2 người đứng xa ở bên phải
        boxes = [
            [100, 200, 140, 300],
            [150, 205, 190, 305],
            [195, 200, 235, 300],
            [800, 200, 840, 300],
            [845, 202, 885, 302],
        ]
        clusters = ev.clusters(boxes)
        self.assertEqual(clusters, [[0, 1, 2], [3, 4]])

        # Khoảng cách theo trục Y bị nhân bởi y_scale=2.0
        d_vertical = ev.distance([100, 200, 140, 300], [100, 250, 140, 350])
        self.assertAlmostEqual(d_vertical, 100.0, places=3)


class TestCrowdPersistence(unittest.TestCase):
    def _make_dets(self, n=5, x0=100.0, y0=100.0):
        return [
            (x0 + i * 25.0, y0, x0 + i * 25.0 + 30.0, y0 + 100.0, 0.9, i + 1)
            for i in range(n)
        ]

    def test_persistence_grace_retry_and_repeat(self):
        cp = CrowdPersistence(
            duration_s=10.0,
            grace_s=2.0,
            hold_s=1.0,
            smoothing_alpha=0.5,
            repeat_interval_s=20.0,
            retry_delay_s=3.0,
            min_display_s=0.0,
        )
        dets = self._make_dets(5)
        clusters = [[0, 1, 2, 3, 4]]
        crowded = [(0, [0, 1, 2, 3, 4])]

        # t=0: xuất hiện cụm nhưng chưa đủ 10s
        display, ready = cp.update(clusters, crowded, dets, now=0.0)
        self.assertEqual(len(display), 1)
        self.assertEqual(ready, [])

        # t=0 -> t=5.0: đám đông duy trì qua các frame liên tiếp (< grace_s=2.0)
        for t in (1.5, 3.0, 4.5, 5.0):
            cp.update(clusters, crowded, dets, now=t)
        # t=5.5 -> t=6.5: mất dấu tạm trong 1.5s (< grace_s=2.0), sau đó quay lại -> không reset
        cp.update([[0, 1]], [], dets[:2], now=5.5)
        display, ready = cp.update(clusters, crowded, dets, now=6.5)
        self.assertEqual(len(display), 1)
        self.assertEqual(ready, [])

        # t=8.0, 9.5 -> t=10.1: tiếp tục duy trì đủ persistence 10s -> ready để publish
        for t in (8.0, 9.5):
            cp.update(clusters, crowded, dets, now=t)
        display, ready = cp.update(clusters, crowded, dets, now=10.1)
        self.assertEqual(len(ready), 1)
        _, _, track_ids = ready[0]

        # Giả lập publish thất bại -> retry sau 3s (frame vẫn cập nhật đều)
        cp.complete_publish(track_ids, False, completed_at=10.2)
        _, ready_soon = cp.update(clusters, crowded, dets, now=11.0)
        self.assertEqual(ready_soon, [])
        cp.update(clusters, crowded, dets, now=12.2)
        _, ready_retry = cp.update(clusters, crowded, dets, now=13.2)
        self.assertEqual(len(ready_retry), 1)

        # Publish thành công -> không bắn lại trước repeat_interval_s=20s
        cp.complete_publish(track_ids, True, completed_at=13.3)
        for t in range(15, 33):
            _, ready_mid = cp.update(clusters, crowded, dets, now=float(t))
            self.assertEqual(ready_mid, [])
        _, ready_repeat = cp.update(clusters, crowded, dets, now=33.5)
        self.assertEqual(len(ready_repeat), 1)


class TestCrowdFormatter(unittest.TestCase):
    def test_bbox_normalization_and_severity(self):
        self.assertEqual(crowd_severity(4, 5, 10), "LOW")
        self.assertEqual(crowd_severity(5, 5, 10), "MEDIUM")
        self.assertEqual(crowd_severity(10, 5, 10), "HIGH")

        dets = [
            (100.0, 100.0, 200.0, 300.0, 0.85, 1),
            (120.0, 110.0, 220.0, 310.0, 0.90, 2),
            (900.0, 400.0, 950.0, 500.0, 0.88, 3),
        ]
        clusters = [[0, 1], [2]]
        from main_app.core.crowd_persistence import DisplayCrowd

        crowds = [
            DisplayCrowd(
                crowd_id=1,
                bbox=(100.0, 100.0, 220.0, 310.0),
                person_count=5,
                member_indices=(0, 1),
                track_ids=(1, 2),
                holding=False,
            )
        ]
        out = build_bbox_detections(
            dets, clusters, crowds, 1280, 720, True, padding_percent=10.0
        )
        classes = {d["class"] for d in out}
        self.assertEqual(classes, {"person", "crowd"})
        for item in out:
            for coord in item["bbox"]:
                self.assertGreaterEqual(coord, 0.0)
                self.assertLessEqual(coord, 1.0)

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        annotated = annotate_crowd_frame(frame, crowds, 10.0)
        self.assertEqual(annotated.shape, frame.shape)


class TestVmsCameraManagerAndConfig(unittest.TestCase):
    def test_reconcile_filters_and_updates(self):
        started = []
        stopped = []
        mgr = CameraManager(on_start=started.append, on_stop=stopped.append)

        payload_1 = (
            b'{"cameras":['
            b'{"id":"id-1","code":"CAM_1","ai_modules":["CROWD_DETECTION"],'
            b'"rtsp_url":"rtsp://raw/1","restream_urls":{"CROWD_DETECTION":"rtsp://restream/1"}},'
            b'{"id":"id-2","code":"CAM_2","ai_modules":["FACE"],"rtsp_url":"rtsp://raw/2"}'
            b"]}"
        )
        mgr.get_camera(payload_1)
        self.assertEqual(len(started), 1)
        self.assertEqual(started[0].code, "CAM_1")
        self.assertEqual(started[0].rtsp_url, "rtsp://restream/1")
        self.assertEqual(stopped, [])

        # Đổi URL -> stop cũ + start mới
        payload_2 = (
            b'{"cameras":[{"id":"id-1","code":"CAM_1","ai_modules":["CROWD_DETECTION"],'
            b'"rtsp_url":"rtsp://new/1"}]}'
        )
        mgr.get_camera(payload_2)
        self.assertEqual(stopped, ["CAM_1"])
        self.assertEqual(len(started), 2)
        self.assertEqual(started[1].rtsp_url, "rtsp://new/1")

    def test_param_config_validation(self):
        cfg = load_param_config()
        self.assertEqual(cfg.streammux.width, 1280)
        self.assertEqual(cfg.streammux.height, 720)
        bad = load_param_config()
        bad.crowd.persistence_seconds = 0
        with self.assertRaises(ValueError):
            validate_param_config(bad)


class TestThreadWorkerToEventIntegration(unittest.TestCase):
    def test_worker_emits_event_and_receives_completion(self):
        q = LatestFrameSlot()
        cam = CameraConfig(index=0, id="uuid-cam-01", code="CAM_TEST", name="Test")
        dummy_mqtt = MagicMock()
        dummy_mqtt.is_connected.return_value = True

        published_calls = []

        def fake_publish_crowd(client, event):
            published_calls.append(event)
            return True, "ok", {"snapshot_url": "crowd/test.jpg"}

        event_thread = ThreadCrowdEvent(mqtt_client_getter=lambda: dummy_mqtt)
        worker = ThreadCrowdWorker(
            camera_config=cam,
            tracking_queue=q,
            mqtt_client_getter=lambda: dummy_mqtt,
        )
        worker.sig_crowd.connect(event_thread.enqueue, 1)

        with (
            patch.object(mainConfig, "EVENT_ENABLED", True),
            patch.object(mainConfig, "VMS_S3_ENDPOINT", "http://127.0.0.1:9000"),
            patch.object(mainConfig, "VMS_S3_BUCKET", "vms-captures"),
            patch.object(mainConfig, "VMS_S3_ACCESS_KEY", "atin"),
            patch.object(paramConfig.crowd, "persistence_seconds", 0.15),
            patch.object(paramConfig.crowd, "min_persons", 5),
            patch("main_app.threads.thread_crowd_event.publish_crowd_event", side_effect=fake_publish_crowd),
            patch("main_app.threads.thread_crowd_event.log_post_event"),
            patch("main_app.threads.thread_crowd_worker.publish_bbox", return_value=True),
        ):
            event_thread.start()
            worker.start()

            frame_rgba = np.zeros((720, 1280, 4), dtype=np.uint8)
            dets = [
                {
                    "track_id": i + 1,
                    "bbox": [100 + i * 20, 100, 140 + i * 20, 220],
                    "confidence": 0.9,
                    "class_id": 0,
                }
                for i in range(5)
            ]

            for _ in range(8):
                q.put({"detections": dets, "frame": frame_rgba, "frame_size": [1280, 720]})
                time.sleep(0.05)

            deadline = time.time() + 3.0
            while not published_calls and time.time() < deadline:
                time.sleep(0.05)

            worker.stop()
            worker.wait(2000)
            event_thread.stop()
            event_thread.wait(2000)

        self.assertGreaterEqual(len(published_calls), 1)
        ev = published_calls[0]
        self.assertEqual(ev.camera_code, "CAM_TEST")
        self.assertEqual(ev.total_person_count, 5)
        self.assertIsNotNone(ev.snapshot_jpg)
        self.assertTrue(len(ev.snapshot_jpg) > 100)


class TestYolo26ExporterCompatibility(unittest.TestCase):
    def test_detect_head_end2end_false_and_true_no_feats_keyerror(self):
        """Kiểm chứng wrapper export_yolo26.py chạy sạch với Ultralytics 8.4.x ở cả 2 mode."""
        import torch
        from ultralytics.nn.modules import Detect
        from tools.export_yolo26 import build_deepstream_export_model

        class _TinyBackbone(torch.nn.Module):
            def __init__(self, head: Detect):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 16, kernel_size=8, stride=8)
                self.model = torch.nn.ModuleList([self.conv, head])
                self.nc = head.nc
                self.names = {0: "person"}

            def forward(self, x):
                f = self.conv(x)
                return self.model[-1]([f])

        for end2end_flag in (False, True):
            head = Detect(nc=1, reg_max=16, end2end=end2end_flag, ch=(16,))
            head.stride = torch.tensor([8.0])
            head.end2end = end2end_flag
            net = _TinyBackbone(head)
            wrapped, resolved_e2e, nc, _ = build_deepstream_export_model(
                net, imgsz=(64, 64), dynamic=True
            )
            self.assertEqual(resolved_e2e, end2end_flag)
            self.assertEqual(nc, 1)
            for batch in (1, 2):
                out = wrapped(torch.zeros(batch, 3, 64, 64))
                self.assertEqual(out.ndim, 3)
                self.assertEqual(out.shape[0], batch)
                self.assertEqual(out.shape[2], 6)

        # Kiểm tra thêm trường hợp checkpoint đã fuse() trước khi export (chỉ còn 1 nhánh)
        head_fused = Detect(nc=1, reg_max=16, end2end=True, ch=(16,))
        head_fused.stride = torch.tensor([8.0])
        head_fused.end2end = True
        head_fused.fuse()
        net_fused = _TinyBackbone(head_fused)
        wrapped_fused, resolved_fused, _, _ = build_deepstream_export_model(
            net_fused, imgsz=(64, 64), dynamic=True, requested_end2end=False
        )
        self.assertTrue(resolved_fused)
        out_fused = wrapped_fused(torch.zeros(1, 3, 64, 64))
        self.assertEqual(out_fused.shape[2], 6)


class TestLatestFrameSlot(unittest.TestCase):
    def test_overwrite_keeps_newest_and_counts_drops(self):
        slot = LatestFrameSlot()
        slot.put({"seq": 1})
        slot.put({"seq": 2})
        slot.put({"seq": 3})

        got = slot.get(timeout=0.05)
        self.assertEqual(got["seq"], 3)
        self.assertEqual(slot.pop_drop_counts(), (2, 0))
        self.assertEqual(slot.pop_drop_counts(), (0, 0))

    def test_stale_frame_evicted_when_older_than_max_age(self):
        slot = LatestFrameSlot()
        slot.put({"seq": 99, "captured_at": time.monotonic() - 1.0})
        with self.assertRaises(Empty):
            slot.get(timeout=0.02, max_age_s=0.40)
        self.assertEqual(slot.pop_drop_counts(), (0, 1))


class TestS3StorageAndEnvParsing(unittest.TestCase):
    def test_s3_client_disables_default_checksum_for_minio(self):
        reset_s3_client()
        captured = {}

        def fake_client(service_name, **kwargs):
            captured["service_name"] = service_name
            captured.update(kwargs)
            return MagicMock()

        with (
            patch.object(mainConfig, "VMS_S3_ENDPOINT", "http://127.0.0.1:9000"),
            patch.object(mainConfig, "VMS_S3_ACCESS_KEY", "atin"),
            patch.object(mainConfig, "VMS_S3_SECRET_KEY", "secret"),
            patch("main_app.services.s3_storage.boto3.client", side_effect=fake_client),
        ):
            _get_s3_client()

        reset_s3_client()
        cfg = captured["config"]
        self.assertEqual(captured["service_name"], "s3")
        self.assertEqual(getattr(cfg, "request_checksum_calculation", None), "when_required")
        self.assertEqual(getattr(cfg, "response_checksum_validation", None), "when_required")

    def test_upload_snapshot_detailed_reports_403_auth_error(self):
        from botocore.exceptions import ClientError

        fake_s3 = MagicMock()
        fake_s3.put_object.side_effect = ClientError(
            {
                "Error": {"Code": "SignatureDoesNotMatch", "Message": "Bad sig"},
                "ResponseMetadata": {"HTTPStatusCode": 403},
            },
            "PutObject",
        )
        with (
            patch.object(mainConfig, "VMS_S3_ENDPOINT", "http://127.0.0.1:9000"),
            patch.object(mainConfig, "VMS_S3_BUCKET", "vms-captures"),
            patch.object(mainConfig, "VMS_S3_ACCESS_KEY", "atin"),
            patch("main_app.services.s3_storage._get_s3_client", return_value=fake_s3),
        ):
            key, detail, is_auth = upload_snapshot_detailed(b"\xff\xd8\xff", "cam-uuid-1")

        self.assertIsNone(key)
        self.assertIn("SignatureDoesNotMatch", detail)
        self.assertTrue(is_auth)

    def test_event_thread_throttles_duplicate_error_payload_saves(self):
        evt_thread = ThreadCrowdEvent()
        self.assertTrue(evt_thread._should_save_failed_payload("CAM_1", "S3 SignatureDoesNotMatch (HTTP 403): x"))
        self.assertFalse(evt_thread._should_save_failed_payload("CAM_1", "S3 SignatureDoesNotMatch (HTTP 403): x"))
        self.assertTrue(evt_thread._should_save_failed_payload("CAM_2", "S3 SignatureDoesNotMatch (HTTP 403): x"))

    def test_env_preserves_hash_and_examples_are_empty(self):
        env_vals = dotenv.dotenv_values(PROJECT_ROOT / ".env")
        self.assertEqual(env_vals.get("MQTT_PASS"), "team1@123#")
        self.assertEqual(env_vals.get("VMS_S3_SECRET_KEY"), "Atin@123#")
        self.assertEqual(env_vals.get("MQTT_CLIENT_ID"), "phan_van_quan")

        example_vals = dotenv.dotenv_values(PROJECT_ROOT / ".env.example")
        self.assertGreater(len(example_vals), 10)
        for key, val in example_vals.items():
            self.assertEqual(val, "", f".env.example key {key} must be empty")

        with open(PROJECT_ROOT / "resources" / "configs" / "cameras.example.yaml", encoding="utf-8") as f:
            cams_example = yaml.safe_load(f)
        self.assertEqual(len(cams_example["cameras"]), 1)
        cam0 = cams_example["cameras"][0]
        for field in ("id", "code", "name", "rtsp", "group"):
            self.assertEqual(cam0[field], "")
        self.assertEqual(cam0["roi"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
