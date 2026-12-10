"""Unit tests cho CrowdPersistence & crowd_formatter (chạy độc lập trên Windows Python 3.11)."""
from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _build_isolated_core():
    """Nạp crowd_persistence & crowd_formatter mà không phụ thuộc yaml/cv2 khi chạy trên Windows."""
    pkg_name = "_isolated_crowd_pkg"
    for key in list(sys.modules):
        if key == pkg_name or key.startswith(f"{pkg_name}."):
            del sys.modules[key]

    root_pkg = types.ModuleType(pkg_name)
    root_pkg.__path__ = [str(PROJECT_ROOT / "main_app")]
    sys.modules[pkg_name] = root_pkg

    models_pkg = types.ModuleType(f"{pkg_name}.models")
    models_pkg.__path__ = [str(PROJECT_ROOT / "main_app" / "models")]
    sys.modules[f"{pkg_name}.models"] = models_pkg

    @dataclass
    class _StubCrowdConfig:
        min_persons: int = 5
        persistence_seconds: float = 300.0
        track_grace_seconds: float = 3.5
        spatial_iou_threshold: float = 0.25
        center_distance_ratio: float = 0.8
        event_repeat_interval_seconds: float = 900.0
        event_retry_delay_seconds: float = 5.0
        bbox_padding_percent: float = 10.0
        severity_medium_min_persons: int = 5
        severity_high_min_persons: int = 10
        overlap_merge_iou: float = 0.45
        overlap_merge_containment: float = 0.60

    @dataclass
    class _StubBBoxConfig:
        publish_all_person: bool = True
        hold_seconds: float = 1.0
        min_display_seconds: float = 1.5
        smoothing_alpha: float = 0.25
        publish_max_fps: float = 10.0
        max_frame_age_seconds: float = 0.35

    @dataclass
    class _StubParamConfig:
        crowd: _StubCrowdConfig = field(default_factory=_StubCrowdConfig)
        bbox: _StubBBoxConfig = field(default_factory=_StubBBoxConfig)

    param_mod = types.ModuleType(f"{pkg_name}.models.param_config")
    param_mod.paramConfig = _StubParamConfig()
    sys.modules[f"{pkg_name}.models.param_config"] = param_mod

    spec_ev = importlib.util.spec_from_file_location(
        f"{pkg_name}.models.crowd_event",
        PROJECT_ROOT / "main_app" / "models" / "crowd_event.py",
    )
    ev_mod = importlib.util.module_from_spec(spec_ev)
    sys.modules[f"{pkg_name}.models.crowd_event"] = ev_mod
    spec_ev.loader.exec_module(ev_mod)

    core_pkg = types.ModuleType(f"{pkg_name}.core")
    core_pkg.__path__ = [str(PROJECT_ROOT / "main_app" / "core")]
    sys.modules[f"{pkg_name}.core"] = core_pkg

    spec_cp = importlib.util.spec_from_file_location(
        f"{pkg_name}.core.crowd_persistence",
        PROJECT_ROOT / "main_app" / "core" / "crowd_persistence.py",
    )
    cp_mod = importlib.util.module_from_spec(spec_cp)
    sys.modules[f"{pkg_name}.core.crowd_persistence"] = cp_mod
    spec_cp.loader.exec_module(cp_mod)

    cv2_stubbed = False
    if "cv2" not in sys.modules:
        try:
            import cv2  # noqa: F401
        except ImportError:
            cv2_stubbed = True
            fake_cv2 = types.ModuleType("cv2")
            fake_cv2.FONT_HERSHEY_SIMPLEX = 0
            fake_cv2.LINE_AA = 16
            fake_cv2.rectangle = lambda *_a, **_kw: None
            fake_cv2.putText = lambda *_a, **_kw: None
            fake_cv2.getTextSize = lambda text, *_a, **_kw: ((len(text) * 12, 18), 6)
            sys.modules["cv2"] = fake_cv2

    spec_cf = importlib.util.spec_from_file_location(
        f"{pkg_name}.core.crowd_formatter",
        PROJECT_ROOT / "main_app" / "core" / "crowd_formatter.py",
    )
    cf_mod = importlib.util.module_from_spec(spec_cf)
    sys.modules[f"{pkg_name}.core.crowd_formatter"] = cf_mod
    spec_cf.loader.exec_module(cf_mod)

    if cv2_stubbed:
        sys.modules.pop("cv2", None)

    return cp_mod, cf_mod


cp_mod, cf_mod = _build_isolated_core()
CrowdPersistence = cp_mod.CrowdPersistence
DisplayCrowd = cp_mod.DisplayCrowd
_CrowdCandidate = cp_mod._CrowdCandidate
_MAX_HISTORY_TRACK_IDS = cp_mod._MAX_HISTORY_TRACK_IDS
_bbox_containment = cp_mod._bbox_containment
_bbox_iou = cp_mod._bbox_iou
_merge_lifecycle_state = cp_mod._merge_lifecycle_state

annotate_crowd_frame = cf_mod.annotate_crowd_frame
build_bbox_detections = cf_mod.build_bbox_detections


class _RecordingCv2:
    FONT_HERSHEY_SIMPLEX = 0
    LINE_AA = 16

    def __init__(self) -> None:
        self.filled_rects: list[tuple[int, int, int, int]] = []
        self.filled_colors: list[tuple[int, int, int]] = []
        self.texts: list[str] = []

    def getTextSize(self, text, _font, _scale, _thickness):
        return (len(text) * 14, 20), 6

    def rectangle(self, _img, pt1, pt2, color, thickness):
        if thickness == -1:
            self.filled_rects.append((pt1[0], pt1[1], pt2[0], pt2[1]))
            self.filled_colors.append(color)

    def putText(self, _img, text, *_args):
        self.texts.append(text)


class TestCrowdPersistenceFixes(unittest.TestCase):
    @staticmethod
    def _make_person_row(
        track_ids: list[int],
        x0: float = 100.0,
        y0: float = 100.0,
        dx: float = 25.0,
        w: float = 40.0,
        h: float = 120.0,
    ):
        return [
            (x0 + i * dx, y0, x0 + i * dx + w, y0 + h, 0.9, tid)
            for i, tid in enumerate(track_ids)
        ]

    @staticmethod
    def _new_cp(
        duration_s: float = 300.0,
        grace_s: float = 3.5,
        hold_s: float = 1.0,
        repeat_interval_s: float = 900.0,
        retry_delay_s: float = 5.0,
        smoothing_alpha: float = 1.0,
        min_display_s: float = 0.0,
        min_persons: int = 5,
    ) -> CrowdPersistence:
        return CrowdPersistence(
            duration_s=duration_s,
            grace_s=grace_s,
            hold_s=hold_s,
            smoothing_alpha=smoothing_alpha,
            spatial_iou_threshold=0.25,
            center_distance_ratio=0.8,
            repeat_interval_s=repeat_interval_s,
            retry_delay_s=retry_delay_s,
            overlap_merge_iou=0.45,
            overlap_merge_containment=0.60,
            min_display_s=min_display_s,
            min_persons=min_persons,
        )

    def test_split_with_small_cluster_first_and_remerge_no_duplicate_burst(self):
        """Tái hiện 05:36:10..28 & 06:41:03->06:42:03: cụm 5 tách ra ở index 0 rồi gộp lại không bắn trùng."""
        cp = self._new_cp()
        all_ids = list(range(1, 28))
        dets_full = self._make_person_row(all_ids, x0=100.0, y0=200.0, dx=22.0)
        full_cluster = list(range(27))

        # Tích luỹ đủ 300s với 27 người (nhịp <= grace_s=3.5s)
        for t in range(0, 300, 2):
            _, ready = cp.update([full_cluster], [(0, full_cluster)], dets_full, now=float(t))
            self.assertEqual(ready, [])

        _, ready = cp.update([full_cluster], [(0, full_cluster)], dets_full, now=300.0)
        self.assertEqual(len(ready), 1)
        _, _, pub_ids = ready[0]
        cp.complete_publish(pub_ids, True, completed_at=300.2)

        # Tách 10 lần trong 60s kế tiếp: cụm 5 người ở index 0 (xa nhẹ), cụm 22 người ở index 1, rồi gộp lại
        dets_split = (
            self._make_person_row(all_ids[:5], x0=100.0, y0=200.0, dx=20.0)
            + self._make_person_row(all_ids[5:], x0=350.0, y0=200.0, dx=22.0)
        )
        split_clusters = [list(range(0, 5)), list(range(5, 27))]
        split_crowded = [(0, split_clusters[0]), (1, split_clusters[1])]

        for step in range(10):
            t_split = 305.0 + step * 5.0
            _, ready_split = cp.update(split_clusters, split_crowded, dets_split, now=t_split)
            self.assertEqual(ready_split, [], f"Duplicate event on split at t={t_split}")

            t_merge = t_split + 1.0
            _, ready_merge = cp.update(
                [full_cluster], [(0, full_cluster)], dets_full, now=t_merge
            )
            self.assertEqual(ready_merge, [], f"Duplicate event on re-merge at t={t_merge}")

        # Không lặp lại trước repeat_interval_s = 900s (nhịp <= grace_s=3.5s)
        for t in range(358, 1200, 2):
            _, ready_before_repeat = cp.update(
                [full_cluster], [(0, full_cluster)], dets_full, now=float(t)
            )
            self.assertEqual(ready_before_repeat, [])

        # Đúng repeat_interval_s = 900s (300.2 + 900 = 1200.2) -> cho phép bắn lại 1 lần
        _, ready_repeat = cp.update(
            [full_cluster], [(0, full_cluster)], dets_full, now=1201.0
        )
        self.assertEqual(len(ready_repeat), 1)

    def test_inflight_split_and_remerge_no_parallel_publish(self):
        """Đang upload S3 (chưa complete_publish) mà tách/gộp liên tục vẫn không được bắn song song."""
        cp = self._new_cp()
        all_ids = list(range(1, 26))
        dets_full = self._make_person_row(all_ids, x0=100.0, y0=200.0, dx=22.0)
        full_cluster = list(range(25))

        for t in range(0, 300, 2):
            cp.update([full_cluster], [(0, full_cluster)], dets_full, now=float(t))
        _, ready = cp.update([full_cluster], [(0, full_cluster)], dets_full, now=300.0)
        self.assertEqual(len(ready), 1)
        _, _, pub_ids = ready[0]

        dets_split = (
            self._make_person_row(all_ids[:5], x0=100.0, y0=200.0, dx=20.0)
            + self._make_person_row(all_ids[5:], x0=360.0, y0=200.0, dx=22.0)
        )
        split_clusters = [list(range(0, 5)), list(range(5, 25))]
        split_crowded = [(0, split_clusters[0]), (1, split_clusters[1])]

        for dt in (0.1, 0.2, 0.3):
            _, ready_s = cp.update(split_clusters, split_crowded, dets_split, now=300.0 + dt)
            self.assertEqual(ready_s, [])
            _, ready_m = cp.update(
                [full_cluster], [(0, full_cluster)], dets_full, now=300.0 + dt + 0.05
            )
            self.assertEqual(ready_m, [])

        cp.complete_publish(pub_ids, True, completed_at=300.6)
        _, ready_after = cp.update([full_cluster], [(0, full_cluster)], dets_full, now=301.0)
        self.assertEqual(ready_after, [])

    def test_forced_reverse_absorption_preserves_notified_and_timestamps(self):
        """Nếu candidate mới hấp thụ candidate cũ đã notified, phải giữ đủ notified & last_successful_publish."""
        newer = _CrowdCandidate(
            crowd_id=2,
            track_ids={10, 11, 12, 13, 14},
            started_at=360.0,
            last_seen=362.0,
            last_crowded_at=362.0,
            person_count=5,
            notified=False,
            publishing=False,
            last_publish_attempt=0.0,
            last_successful_publish=None,
        )
        older_notified = _CrowdCandidate(
            crowd_id=1,
            track_ids={1, 2, 3, 4, 5},
            started_at=0.0,
            last_seen=361.0,
            last_crowded_at=361.0,
            person_count=16,
            notified=True,
            publishing=False,
            last_publish_attempt=300.0,
            last_successful_publish=300.3,
        )
        _merge_lifecycle_state(newer, older_notified, now=362.0)
        self.assertEqual(newer.started_at, 0.0)
        self.assertTrue(newer.notified)
        self.assertEqual(newer.last_successful_publish, 300.3)
        self.assertEqual(newer.last_publish_attempt, 300.0)
        self.assertTrue({1, 2, 3, 4, 5, 10, 11}.issubset(newer.history_track_ids))

    def test_respawn_after_grace_suppressed_by_spatial_cooldown(self):
        """Rớt quá grace_s=3.5s rồi xuất hiện lại ở đúng vị trí với track_id mới vẫn bị chặn trong repeat_interval."""
        cp = self._new_cp(duration_s=300.0, grace_s=3.5, repeat_interval_s=900.0)
        dets_a = self._make_person_row([1, 2, 3, 4, 5], x0=200.0, y0=200.0, dx=25.0)
        c5 = [0, 1, 2, 3, 4]

        for t in range(0, 300, 2):
            cp.update([c5], [(0, c5)], dets_a, now=float(t))
        _, ready = cp.update([c5], [(0, c5)], dets_a, now=300.0)
        self.assertEqual(len(ready), 1)
        cp.complete_publish(ready[0][2], True, completed_at=300.2)

        # Mất dấu 5s (> grace_s=3.5s) -> candidate bị xoá
        cp.update([], [], [], now=306.0)
        self.assertFalse(cp.has_active_candidates())

        # Xuất hiện lại ở cùng bbox nhưng toàn bộ track_id mới (101..105), giữ đủ 300s (t=610..900 < 1200)
        dets_b = self._make_person_row([101, 102, 103, 104, 105], x0=205.0, y0=202.0, dx=25.0)
        for t in range(310, 902, 2):
            _, ready_suppressed = cp.update([c5], [(0, c5)], dets_b, now=float(t))
            self.assertEqual(ready_suppressed, [])

        # Quá repeat_interval_s (1200.2s) -> cho phép bắn lại
        for t in range(902, 1202, 2):
            cp.update([c5], [(0, c5)], dets_b, now=float(t))
        _, ready_after_cooldown = cp.update([c5], [(0, c5)], dets_b, now=1201.0)
        self.assertEqual(len(ready_after_cooldown), 1)

    def test_separate_crowd_not_suppressed_by_other_cooldown(self):
        """Đám đông #1 bên trái đã notified; đám đông #2 bên phải (dù từng dính 1 người đi qua) vẫn phải bắn."""
        cp = self._new_cp(duration_s=10.0, repeat_interval_s=900.0)
        dets_left = self._make_person_row([1, 2, 3, 4, 5], x0=50.0, y0=200.0, dx=20.0)
        dets_right = self._make_person_row([50, 51, 52, 53, 54], x0=900.0, y0=200.0, dx=20.0)
        dets = dets_left + dets_right
        c_left = [0, 1, 2, 3, 4]
        c_right = [5, 6, 7, 8, 9]

        for t in (0.0, 2.0, 4.0, 6.0, 8.0):
            cp.update([c_left, c_right], [(0, c_left), (1, c_right)], dets, now=t)
        _, ready1 = cp.update([c_left, c_right], [(0, c_left), (1, c_right)], dets, now=10.0)
        self.assertEqual(len(ready1), 2)
        for _, _, tids in ready1:
            cp.complete_publish(tids, True, completed_at=10.1)

        # Tạo kịch bản khác: trái notified trước, phải mới xuất hiện trễ hơn -> 1 người từ trái sang phải vẫn bắn cho phải
        cp2 = self._new_cp(duration_s=10.0, repeat_interval_s=900.0)
        for t in (0.0, 2.0, 4.0):
            cp2.update([c_left], [(0, c_left)], dets_left, now=t)
        for t in (6.0, 8.0):
            cp2.update([c_left, c_right], [(0, c_left), (1, c_right)], dets, now=t)
        _, ready_left = cp2.update([c_left, c_right], [(0, c_left), (1, c_right)], dets, now=10.0)
        self.assertEqual(len(ready_left), 1)
        cp2.complete_publish(ready_left[0][2], True, completed_at=10.1)

        dets_walk = (
            self._make_person_row([2, 3, 4, 5, 6], x0=50.0, y0=200.0, dx=20.0)
            + self._make_person_row([1, 50, 51, 52, 53, 54], x0=890.0, y0=200.0, dx=20.0)
        )
        c_right_6 = [5, 6, 7, 8, 9, 10]
        cp2.update([c_left, c_right_6], [(0, c_left), (1, c_right_6)], dets_walk, now=13.0)
        _, ready_right = cp2.update([c_left, c_right_6], [(0, c_left), (1, c_right_6)], dets_walk, now=16.2)
        self.assertEqual(len(ready_right), 1)
        self.assertIn(50, ready_right[0][2])

    def test_retry_after_failed_publish_and_repeat(self):
        """Publish thất bại phải xoá pending để retry sau retry_delay_s; thành công thì lặp sau repeat_interval_s."""
        cp = self._new_cp(duration_s=10.0, retry_delay_s=3.0, repeat_interval_s=20.0)
        dets = self._make_person_row([1, 2, 3, 4, 5])
        c5 = [0, 1, 2, 3, 4]

        for t in (0.0, 2.0, 4.0, 6.0, 8.0):
            cp.update([c5], [(0, c5)], dets, now=t)
        _, ready = cp.update([c5], [(0, c5)], dets, now=10.0)
        self.assertEqual(len(ready), 1)
        tids = ready[0][2]

        cp.complete_publish(tids, False, completed_at=10.1)
        _, soon = cp.update([c5], [(0, c5)], dets, now=11.5)
        self.assertEqual(soon, [])
        _, retry = cp.update([c5], [(0, c5)], dets, now=13.2)
        self.assertEqual(len(retry), 1)

        cp.complete_publish(retry[0][2], True, completed_at=13.3)
        for t in range(15, 33, 2):
            _, mid = cp.update([c5], [(0, c5)], dets, now=float(t))
            self.assertEqual(mid, [])
        _, repeat = cp.update([c5], [(0, c5)], dets, now=33.5)
        self.assertEqual(len(repeat), 1)

    def test_history_track_ids_bounded_without_full_wipe(self):
        """Vượt >64 hoặc >128 track ID không bị xoá sạch lịch sử; giữ nguyên giới hạn _MAX_HISTORY_TRACK_IDS."""
        cp = self._new_cp(duration_s=300.0)
        for step in range(40):
            tids = [step * 4 + k + 1 for k in range(5)]
            dets = self._make_person_row(tids, x0=100.0, y0=100.0, dx=20.0)
            c5 = [0, 1, 2, 3, 4]
            cp.update([c5], [(0, c5)], dets, now=float(step))

        self.assertEqual(len(cp._candidates), 1)
        cand = cp._candidates[0]
        self.assertLessEqual(len(cand.history_track_ids), _MAX_HISTORY_TRACK_IDS)
        self.assertTrue(cand.track_ids.issubset(cand.history_track_ids))
        self.assertEqual(cand.started_at, 0.0)

    def test_overlap_merge_containment_and_iou_thresholds(self):
        """Nested containment >= 0.60 hoặc IoU >= 0.45 gộp 1 box với đúng person_count; overlap 25% giữ 2 box."""
        # Case 1: Cụm nhỏ nằm lọt 100% (hoặc >=65%) trong cụm lớn dù IoU < 0.25 -> phải gộp thành 1
        cp1 = self._new_cp()
        dets_nested = (
            self._make_person_row(list(range(1, 7)), x0=100.0, y0=100.0, dx=70.0, w=50.0, h=200.0)
            + self._make_person_row(list(range(7, 12)), x0=180.0, y0=140.0, dx=25.0, w=35.0, h=90.0)
        )
        c_big = list(range(0, 6))
        c_small = list(range(6, 11))
        display1, _ = cp1.update(
            [c_big, c_small], [(0, c_big), (1, c_small)], dets_nested, now=0.0
        )
        self.assertEqual(len(display1), 1)
        self.assertEqual(display1[0].person_count, 11)

        # Case 2: Hai cụm bằng nhau chồng ~62% diện tích (IoU ~0.45, containment=0.62) -> gộp 1
        cp2 = self._new_cp()
        dets_62 = (
            [(100.0, 100.0, 300.0, 300.0, 0.9, i) for i in range(1, 6)]
            + [(176.0, 100.0, 376.0, 300.0, 0.9, i) for i in range(6, 11)]
        )
        display2, _ = cp2.update(
            [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]],
            [(0, [0, 1, 2, 3, 4]), (1, [5, 6, 7, 8, 9])],
            dets_62,
            now=0.0,
        )
        self.assertEqual(len(display2), 1)
        self.assertEqual(display2[0].person_count, 10)

        # Case 3: Hai cụm chồng nhẹ 25% (<0.45 và <0.60) -> giữ 2 box tách biệt
        cp3 = self._new_cp()
        dets_25 = (
            [(100.0, 100.0, 300.0, 300.0, 0.9, i) for i in range(1, 6)]
            + [(250.0, 100.0, 450.0, 300.0, 0.9, i) for i in range(6, 11)]
        )
        display3, _ = cp3.update(
            [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]],
            [(0, [0, 1, 2, 3, 4]), (1, [5, 6, 7, 8, 9])],
            dets_25,
            now=0.0,
        )
        self.assertEqual(len(display3), 2)

    def test_active_absorbs_nested_holding_candidate(self):
        """Candidate active phải hấp thụ candidate holding lọt lòng >=60% dù IoU < 0.35."""
        cp = self._new_cp(hold_s=2.0, grace_s=3.5)
        small_dets = self._make_person_row([1, 2, 3, 4, 5], x0=200.0, y0=160.0, dx=20.0, w=30.0, h=80.0)
        cp.update([[0, 1, 2, 3, 4]], [(0, [0, 1, 2, 3, 4])], small_dets, now=0.0)

        # Cụm lớn bao trọn vùng của cụm nhỏ (track_id khác, IoU thấp vì lớn hơn nhiều, containment=1.0)
        big_dets = self._make_person_row([10, 11, 12, 13, 14], x0=100.0, y0=100.0, dx=100.0, w=60.0, h=250.0)
        display, _ = cp.update([[0, 1, 2, 3, 4]], [(0, [0, 1, 2, 3, 4])], big_dets, now=0.5)
        self.assertEqual(len(cp._candidates), 1)
        self.assertEqual(len(display), 1)
        self.assertEqual(cp._candidates[0].started_at, 0.0)

    def test_display_merge_handles_transient_ema_lag(self):
        """Khi raw box đã tách nhưng smoothed_bbox (EMA) còn chồng >60%, chỉ hiển thị 1 box rồi tách sau khi hết trễ."""
        cp = self._new_cp(smoothing_alpha=0.2, hold_s=1.0)
        box_init_a = [(100.0, 100.0, 400.0, 300.0, 0.9, i) for i in range(1, 6)]
        box_init_b = [(500.0, 100.0, 800.0, 300.0, 0.9, i) for i in range(6, 11)]
        cp.update(
            [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]],
            [(0, [0, 1, 2, 3, 4]), (1, [5, 6, 7, 8, 9])],
            box_init_a + box_init_b,
            now=0.0,
        )

        # Gán smoothed_bbox tạm thời chồng nhau (mô phỏng trễ EMA khi vừa tách)
        cp._candidates[0].smoothed_bbox = (100.0, 100.0, 450.0, 300.0)
        cp._candidates[1].smoothed_bbox = (200.0, 100.0, 500.0, 300.0)
        display_lagged, _ = cp.update(
            [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]],
            [(0, [0, 1, 2, 3, 4]), (1, [5, 6, 7, 8, 9])],
            box_init_a + box_init_b,
            now=0.1,
        )
        self.assertEqual(len(display_lagged), 1)
        self.assertEqual(display_lagged[0].person_count, 10)
        self.assertEqual(len(cp._candidates), 2)

        # Khi EMA tiến dần về 2 vùng tách rời (sau nhiều frame) -> tự hiển thị lại 2 cụm riêng biệt
        for step in range(2, 30):
            display_sep, _ = cp.update(
                [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]],
                [(0, [0, 1, 2, 3, 4]), (1, [5, 6, 7, 8, 9])],
                box_init_a + box_init_b,
                now=step * 0.1,
            )
        self.assertEqual(len(display_sep), 2)

    def test_formatter_single_vs_multi_crowd_and_pill_anti_overlap(self):
        """VMS realtime & snapshot đều đồng nhất đỏ, chỉ hiện số người (không #1/#2) và pill không đè nhau."""
        single = [
            DisplayCrowd(
                crowd_id=3,
                bbox=(100.0, 120.0, 300.0, 320.0),
                person_count=6,
                member_indices=(0, 1, 2, 3, 4, 5),
                track_ids=(1, 2, 3, 4, 5, 6),
                holding=False,
            )
        ]
        out_single = build_bbox_detections([], [], single, 1280, 720, False, 10.0)
        self.assertEqual(out_single[0]["color"], "#ff0000")
        self.assertEqual(out_single[0]["label"], "6 người")

        # 2 đám đông đặt gần nhau theo X/Y sao cho pill nhãn phía trên dễ va chạm nếu không né
        multi = [
            DisplayCrowd(
                crowd_id=5,
                bbox=(200.0, 100.0, 380.0, 300.0),
                person_count=12,
                member_indices=(0, 1, 2, 3, 4),
                track_ids=(1, 2, 3, 4, 5),
                holding=False,
            ),
            DisplayCrowd(
                crowd_id=2,
                bbox=(120.0, 105.0, 300.0, 305.0),
                person_count=8,
                member_indices=(5, 6, 7, 8, 9),
                track_ids=(6, 7, 8, 9, 10),
                holding=False,
            ),
        ]
        out_multi = build_bbox_detections([], [], multi, 1280, 720, False, 0.0)
        by_cid = {item["cluster_id"]: item for item in out_multi}
        self.assertEqual(by_cid[2]["color"], "#ff0000")
        self.assertEqual(by_cid[5]["color"], "#ff0000")
        self.assertEqual(by_cid[2]["label"], "8 người")
        self.assertEqual(by_cid[5]["label"], "12 người")

        rec_cv2 = _RecordingCv2()
        old_cv2 = cf_mod.cv2
        cf_mod.cv2 = rec_cv2
        try:
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            annotated = annotate_crowd_frame(frame, multi, 0.0)
            self.assertEqual(annotated.shape, frame.shape)
        finally:
            cf_mod.cv2 = old_cv2

        self.assertEqual(len(rec_cv2.filled_rects), 2)
        self.assertEqual(rec_cv2.filled_colors, [(0, 0, 255), (0, 0, 255)])
        self.assertEqual(rec_cv2.texts, ["8 nguoi", "12 nguoi"])
        r1, r2 = rec_cv2.filled_rects
        self.assertFalse(cf_mod._rects_overlap(r1, r2))

    def test_min_display_seconds_debounce_and_no_flicker(self):
        """Combo 1: min_display_seconds=1.5s chặn lóe 1 frame khi đi lướt qua mà vẫn giữ timer 300s."""
        cp = self._new_cp(
            duration_s=300.0,
            grace_s=3.5,
            hold_s=1.0,
            min_display_s=1.5,
        )
        dets = self._make_person_row([1, 2, 3, 4, 5], x0=100.0, y0=150.0, dx=25.0)
        c5 = [0, 1, 2, 3, 4]

        # Chớp nhả cách nhau 0.7s (> 0.5s display_gap_reset_s) -> bị ẩn dù candidate vẫn sống (started_at=0.0)
        for t in (0.0, 0.7, 1.4, 2.1):
            disp, ready = cp.update([c5], [(0, c5)], dets, now=t)
            self.assertEqual(disp, [])
            self.assertEqual(ready, [])
            self.assertTrue(cp.has_active_candidates())
            self.assertEqual(cp._candidates[0].started_at, 0.0)

        # Từ t=2.1 duy trì liên tục mỗi 0.25s -> chưa đủ 1.5s thì ẩn, đủ >= 1.5s (t=3.6) mới hiện
        for t in (2.35, 2.60, 2.85, 3.10, 3.35):
            disp, _ = cp.update([c5], [(0, c5)], dets, now=t)
            self.assertEqual(disp, [])
        disp_visible, _ = cp.update([c5], [(0, c5)], dets, now=3.60)
        self.assertEqual(len(disp_visible), 1)

        # Khi đã hiện rồi, hụt nhẹ 0.8s (<= hold_s=1.0s) vẫn giữ được và phục hồi hiện ngay
        disp_hold, _ = cp.update([], [], dets[:2], now=4.40)
        self.assertEqual(len(disp_hold), 1)
        self.assertTrue(disp_hold[0].holding)
        disp_recover, _ = cp.update([c5], [(0, c5)], dets, now=4.50)
        self.assertEqual(len(disp_recover), 1)
        self.assertFalse(disp_recover[0].holding)

        # Trường hợp đặc biệt (như test duration_s=0.15 < min_display_s=1.5): đủ duration_s vẫn hiển thị để vẽ snapshot
        cp_fast = self._new_cp(duration_s=0.15, hold_s=1.0, min_display_s=1.5)
        disp_early, ready_early = cp_fast.update([c5], [(0, c5)], dets, now=0.0)
        self.assertEqual(disp_early, [])
        self.assertEqual(ready_early, [])
        disp_ready, ready_fast = cp_fast.update([c5], [(0, c5)], dets, now=0.20)
        self.assertEqual(len(ready_fast), 1)
        self.assertEqual(len(disp_ready), 1)

    def test_hold_anchor_freezes_instead_of_jumping_to_small_or_unrelated_clusters(self):
        """Combo 2: khi hold không bám cụm 2-3 người hoặc cụm 4 người lạ; chỉ bám cụm >=4 người trùng >=2 track ID."""
        cp = self._new_cp(
            duration_s=300.0,
            grace_s=3.5,
            hold_s=1.0,
            min_display_s=0.0,
            min_persons=5,
        )
        dets_5 = self._make_person_row([1, 2, 3, 4, 5], x0=100.0, y0=100.0, dx=25.0, w=40.0, h=120.0)
        c5 = [0, 1, 2, 3, 4]
        disp0, _ = cp.update([c5], [(0, c5)], dets_5, now=0.0)
        self.assertEqual(len(disp0), 1)
        frozen_box = disp0[0].bbox  # (100.0, 100.0, 240.0, 220.0)

        # 1) Rơi xuống cụm 2 người (1, 2) + 3 người (3, 4, 5) dịch chỗ -> giữ nguyên bbox đóng băng, không nhảy
        dets_split_2_3 = (
            self._make_person_row([1, 2], x0=220.0, y0=100.0, dx=25.0)
            + self._make_person_row([3, 4, 5], x0=360.0, y0=100.0, dx=25.0)
        )
        disp1, _ = cp.update([[0, 1], [2, 3, 4]], [], dets_split_2_3, now=0.2)
        self.assertEqual(len(disp1), 1)
        self.assertTrue(disp1[0].holding)
        self.assertEqual(disp1[0].bbox, frozen_box)
        self.assertEqual(disp1[0].member_indices, ())

        # 2) Cụm 4 người nhưng chỉ trùng đúng 1 track ID (id=1) và 3 người lạ (91, 92, 93) -> vẫn giữ nguyên bbox
        dets_unrelated_4 = self._make_person_row([1, 91, 92, 93], x0=260.0, y0=100.0, dx=25.0)
        disp2, _ = cp.update([[0, 1, 2, 3]], [], dets_unrelated_4, now=0.4)
        self.assertEqual(len(disp2), 1)
        self.assertEqual(disp2[0].bbox, frozen_box)

        # 3) Cụm 4 người trùng >= 2 track ID (1, 2, 3, 4) dịch nhẹ sang x=130..245 -> bám theo hợp lệ
        dets_valid_4 = self._make_person_row([1, 2, 3, 4], x0=130.0, y0=100.0, dx=25.0, w=40.0, h=120.0)
        disp3, _ = cp.update([[0, 1, 2, 3]], [], dets_valid_4, now=0.6)
        self.assertEqual(len(disp3), 1)
        self.assertTrue(disp3[0].holding)
        self.assertEqual(disp3[0].bbox, (130.0, 100.0, 245.0, 220.0))
        self.assertEqual(disp3[0].member_indices, (0, 1, 2, 3))

        # 4) Quá hold_s=1.0s không quay lại >=5 người -> ẩn khỏi display_crowds nhưng candidate vẫn sống < grace_s=3.5s
        disp_expired, _ = cp.update([[0, 1, 2, 3]], [], dets_valid_4, now=1.2)
        self.assertEqual(disp_expired, [])
        self.assertTrue(cp.has_active_candidates())


if __name__ == "__main__":
    unittest.main(verbosity=2)
