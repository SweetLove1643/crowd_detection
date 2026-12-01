"""Thread xử lý nghiệp vụ đám đông cho từng camera:
Probe DeepStream -> tracking_queue -> ThreadCrowdWorker -> (BBox MQTT QoS 0 + sig_crowd -> ThreadCrowdEvent).
"""
import logging
import queue
import time
from datetime import datetime
from pathlib import Path
from queue import Empty, Queue
from typing import Callable, Optional, Union

import cv2
import numpy as np
from PyQt5 import QtCore

from ..core import (
    CrowdPersistence,
    ProximityEvaluator,
    annotate_crowd_frame,
    build_bbox_detections,
)
from ..helpers.ds_metrics import DeepStreamMetrics
from ..helpers.frame_slot import LatestFrameSlot
from ..helpers.log import tlog
from ..helpers.utils import encode_jpeg, foot_point_in_polygon, prune_old_files, rgba_to_bgr
from ..models import CameraConfig, CrowdEvent, paramConfig
from ..services.vms_mqtt import publish_bbox

log = logging.getLogger("crowd_worker")

CROWD_COLOR_HEX = "#ff0000"
PERSON_COLOR_HEX = "#00ff00"

PERFORMANCE_STAGES = (
    "cluster",
    "crowd",
    "bbox_build",
    "bbox_publish",
    "annotate",
    "snapshot_encode",
    "loop",
)


class ThreadCrowdWorker(QtCore.QThread):
    sig_crowd = QtCore.pyqtSignal(object)  # CrowdEvent

    def __init__(
        self,
        parent=None,
        camera_config: CameraConfig = None,
        tracking_queue: Optional[Union[LatestFrameSlot, Queue]] = None,
        mqtt_client_getter: Optional[Callable] = None,
        ds_metrics: Optional[DeepStreamMetrics] = None,
    ) -> None:
        super().__init__(parent)
        self.camera = camera_config
        self.tracking_queue = tracking_queue
        self._mqtt_client_getter = mqtt_client_getter
        self._ds_metrics = ds_metrics
        self.is_active = False
        self._publish_results: Queue = Queue()
        self._class_ids = set(paramConfig.model.class_ids)

    def _on_publish_complete(self, track_ids: set[int], success: bool) -> None:
        self._publish_results.put((track_ids, success))

    def _filter_detections(
        self,
        raw_detections: list[dict],
    ) -> list[tuple[float, float, float, float, float, int | None]]:
        min_conf = paramConfig.model.min_confidence
        roi = self.camera.roi
        result: list[tuple[float, float, float, float, float, int | None]] = []
        for det in raw_detections:
            if det["class_id"] not in self._class_ids:
                continue
            if det["confidence"] < min_conf:
                continue
            bbox = det["bbox"]
            if not foot_point_in_polygon(bbox, roi):
                continue
            tid = det.get("track_id")
            result.append(
                (
                    float(bbox[0]),
                    float(bbox[1]),
                    float(bbox[2]),
                    float(bbox[3]),
                    float(det["confidence"]),
                    int(tid) if tid is not None else None,
                )
            )
        return result

    def run(self) -> None:
        self.is_active = True
        analyzer = ProximityEvaluator()
        crowd_persistence = CrowdPersistence()

        cfg_crowd = paramConfig.crowd
        cfg_bbox = paramConfig.bbox
        cfg_debug = paramConfig.debug

        was_crowded = False
        last_cluster_log_time = 0.0
        last_snapshot_time = 0.0
        last_bbox_publish_time = 0.0
        prev_had_dets = False
        last_frame_time: float | None = None

        fps_frames_10s = 0
        fps_t0 = time.time()

        perf_t0 = time.monotonic()
        perf_frames = 0
        bbox_publish_count = 0
        bbox_publish_ok = 0
        age_total_ms = 0.0
        age_max_ms = 0.0
        age_count = 0
        stage_totals_ms = {s: 0.0 for s in PERFORMANCE_STAGES}
        stage_max_ms = {s: 0.0 for s in PERFORMANCE_STAGES}
        stage_counts = {s: 0 for s in PERFORMANCE_STAGES}

        image_save_dir = Path("resources") / "img_test"
        debug_video_dir = Path("resources") / "debug_videos"
        debug_writer = None
        debug_video_disabled = False

        if cfg_debug.frame_save_enabled:
            image_save_dir.mkdir(parents=True, exist_ok=True)
            prune_old_files(image_save_dir, "*.jpg", cfg_debug.max_saved_frames)
        if cfg_debug.video_enabled:
            debug_video_dir.mkdir(parents=True, exist_ok=True)
            prune_old_files(debug_video_dir, "*.mp4", cfg_debug.max_saved_videos)

        publish_min_interval = (
            1.0 / cfg_bbox.publish_max_fps if cfg_bbox.publish_max_fps > 0.0 else 0.0
        )

        try:
            while self.is_active:
                now_wall = time.time()
                if now_wall - fps_t0 >= 10.0:
                    # Dòng này được tools/check_fps.py đọc lại, giữ nguyên format.
                    tlog("fps", f"camera={self.camera.code} fps={fps_frames_10s // 10}")
                    fps_frames_10s, fps_t0 = 0, now_wall

                try:
                    if isinstance(self.tracking_queue, LatestFrameSlot):
                        payload = self.tracking_queue.get(
                            timeout=0.05,
                            max_age_s=cfg_bbox.max_frame_age_seconds,
                        )
                    else:
                        payload = self.tracking_queue.get(timeout=0.05)
                except Empty:
                    continue

                loop_started = time.perf_counter()
                fps_frames_10s += 1
                now = time.monotonic()
                captured_at = payload.get("captured_at")
                if captured_at is not None:
                    age_ms = max(0.0, (now - float(captured_at)) * 1000.0)
                    age_total_ms += age_ms
                    age_max_ms = max(age_max_ms, age_ms)
                    age_count += 1
                frame_interval_s = (
                    now - last_frame_time
                    if last_frame_time is not None and now > last_frame_time
                    else 0.0
                )
                last_frame_time = now

                frame_rgba = payload.get("frame")
                frame_size = payload.get("frame_size") or [
                    paramConfig.streammux.width,
                    paramConfig.streammux.height,
                ]
                frame_width = int(frame_size[0])
                frame_height = int(frame_size[1])

                dets = self._filter_detections(payload.get("detections", []))

                # 1. Phân cụm theo khoảng cách 2.5D
                t_cluster = time.perf_counter()
                clusters = analyzer.clusters(dets)
                crowded_clusters = [
                    (idx, cluster)
                    for idx, cluster in enumerate(clusters)
                    if len(cluster) >= cfg_crowd.min_persons
                ]
                cluster_ms = (time.perf_counter() - t_cluster) * 1000.0

                # 2. Xác thực đám đông theo thời gian & không gian
                t_crowd = time.perf_counter()
                while True:
                    try:
                        tids, ok = self._publish_results.get_nowait()
                    except queue.Empty:
                        break
                    crowd_persistence.complete_publish(tids, ok, now)

                display_crowds, ready_clusters = crowd_persistence.update(
                    clusters,
                    crowded_clusters,
                    dets,
                    now,
                    frame_interval_s=frame_interval_s,
                )
                is_crowded = bool(display_crowds)
                crowd_ms = (time.perf_counter() - t_crowd) * 1000.0

                # Báo cho DeepStream probe biết khi nào cần copy ảnh RGBA
                self.camera.needs_frame = (
                    crowd_persistence.has_active_candidates()
                    or cfg_debug.video_enabled
                    or cfg_debug.frame_save_enabled
                )

                # 3. Chuẩn bị & gửi BBox realtime lên Web VMS (QoS 0, có throttle)
                t_bbox_build = time.perf_counter()
                bbox_detections = build_bbox_detections(
                    dets,
                    clusters,
                    display_crowds,
                    frame_width,
                    frame_height,
                    cfg_bbox.publish_all_person,
                    cfg_crowd.bbox_padding_percent,
                )
                bbox_build_ms = (time.perf_counter() - t_bbox_build) * 1000.0

                hud_text = (
                    f"Số đám đông: {len(display_crowds)} cụm"
                    if is_crowded
                    else f"Số người phát hiện: {len(dets)}"
                )
                hud_color = CROWD_COLOR_HEX if is_crowded else PERSON_COLOR_HEX

                mqtt_client = self._mqtt_client_getter() if self._mqtt_client_getter else None
                has_dets_now = bool(bbox_detections)
                state_changed = (
                    (is_crowded != was_crowded)
                    or bool(ready_clusters)
                    or (prev_had_dets and not has_dets_now)
                )
                throttle_due = (
                    publish_min_interval <= 0.0
                    or (now - last_bbox_publish_time >= publish_min_interval)
                )

                t_bbox_pub = time.perf_counter()
                if mqtt_client is not None and (has_dets_now or prev_had_dets) and (state_changed or throttle_due):
                    bbox_publish_count += 1
                    if publish_bbox(
                        mqtt_client,
                        self.camera.id,
                        self.camera.code,
                        bbox_detections,
                        hud_text,
                        hud_color,
                    ):
                        bbox_publish_ok += 1
                    last_bbox_publish_time = now
                bbox_publish_ms = (time.perf_counter() - t_bbox_pub) * 1000.0
                prev_had_dets = has_dets_now

                if now - last_cluster_log_time >= cfg_debug.cluster_log_interval_seconds:
                    if clusters or display_crowds:
                        log.info(
                            "Cluster summary camera=%s people=%d clusters=%d display_crowds=%d threshold>=%d",
                            self.camera.code,
                            len(dets),
                            len(clusters),
                            len(display_crowds),
                            cfg_crowd.min_persons,
                        )
                    last_cluster_log_time = now

                has_candidates = crowd_persistence.has_active_candidates()
                if is_crowded and not was_crowded:
                    log.info(
                        "Crowd candidate detected camera=%s active_crowds=%d; waiting %.1fs persistence",
                        self.camera.code,
                        len(display_crowds),
                        cfg_crowd.persistence_seconds,
                    )
                    was_crowded = True
                elif was_crowded and not has_candidates:
                    log.info("Crowd cleared camera=%s", self.camera.code)
                    was_crowded = False

                # 4. Chỉ chuyển đổi màu, vẽ khung & nén JPEG khi thực sự cần (ready_clusters hoặc debug)
                snapshot_due = (
                    cfg_debug.frame_save_enabled
                    and now - last_snapshot_time >= cfg_debug.frame_save_interval_seconds
                )
                needs_annotated = (
                    bool(ready_clusters)
                    or snapshot_due
                    or (cfg_debug.video_enabled and not debug_video_disabled)
                )

                annotate_ms = 0.0
                snapshot_encode_ms = 0.0
                annotated_bgr: Optional[np.ndarray] = None
                snapshot_jpg: Optional[bytes] = None

                if needs_annotated and frame_rgba is not None:
                    t_ann = time.perf_counter()
                    frame_bgr = rgba_to_bgr(frame_rgba)
                    if frame_bgr is not None:
                        annotated_bgr = annotate_crowd_frame(
                            frame_bgr,
                            display_crowds,
                            cfg_crowd.bbox_padding_percent,
                        )
                    annotate_ms = (time.perf_counter() - t_ann) * 1000.0

                    if (ready_clusters or snapshot_due) and annotated_bgr is not None:
                        t_enc = time.perf_counter()
                        snapshot_jpg = encode_jpeg(annotated_bgr, quality=90)
                        snapshot_encode_ms = (time.perf_counter() - t_enc) * 1000.0

                if ready_clusters:
                    event_track_ids = set().union(*(tids for _, _, tids in ready_clusters))
                    if snapshot_jpg is None:
                        # Không có ảnh (vd probe chưa kịp copy frame): hoàn tác trạng thái publishing để thử lại frame kế
                        log.warning(
                            "Crowd event ready camera=%s nhưng chưa có frame ảnh, thử lại frame kế tiếp",
                            self.camera.code,
                        )
                        crowd_persistence.complete_publish(event_track_ids, False, now)
                    else:
                        log.warning(
                            "Persistent crowd detected camera=%s duration=%.1fs clusters=%s",
                            self.camera.code,
                            cfg_crowd.persistence_seconds,
                            [cluster for _, cluster, _ in ready_clusters],
                        )
                        event = CrowdEvent(
                            camera_id=self.camera.id,
                            camera_code=self.camera.code,
                            clusters=[
                                {
                                    "cluster_id": crowd_id,
                                    "person_count": len(cluster),
                                    "detections": cluster,
                                    "track_ids": sorted(t for t in tids if t >= 0),
                                }
                                for crowd_id, cluster, tids in ready_clusters
                            ],
                            snapshot_jpg=snapshot_jpg,
                            track_ids=event_track_ids,
                            on_complete=self._on_publish_complete,
                        )
                        tlog(
                            "crowd",
                            f"camera={self.camera.code} clusters={len(ready_clusters)} people={event.total_person_count}",
                        )
                        self.sig_crowd.emit(event)

                if snapshot_due and snapshot_jpg is not None:
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                    safe_code = "".join(
                        c if c.isalnum() or c in "-_" else "_" for c in self.camera.code
                    )
                    try:
                        (image_save_dir / f"{safe_code}_{ts}.jpg").write_bytes(snapshot_jpg)
                        prune_old_files(image_save_dir, "*.jpg", cfg_debug.max_saved_frames)
                    except OSError:
                        log.exception("Failed to write debug snapshot camera=%s", self.camera.code)
                    last_snapshot_time = now

                if cfg_debug.video_enabled and not debug_video_disabled and annotated_bgr is not None:
                    if debug_writer is None:
                        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                        safe_code = "".join(
                            c if c.isalnum() or c in "-_" else "_" for c in self.camera.code
                        )
                        vpath = debug_video_dir / f"{safe_code}_{ts}.mp4"
                        h, w = annotated_bgr.shape[:2]
                        debug_writer = cv2.VideoWriter(
                            str(vpath),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            cfg_debug.video_fps,
                            (w, h),
                        )
                        if not debug_writer.isOpened():
                            debug_writer.release()
                            debug_writer = None
                            debug_video_disabled = True
                    if debug_writer is not None:
                        debug_writer.write(annotated_bgr)

                loop_ms = (time.perf_counter() - loop_started) * 1000.0
                perf_frames += 1
                for name, val in (
                    ("cluster", cluster_ms),
                    ("crowd", crowd_ms),
                    ("bbox_build", bbox_build_ms),
                    ("bbox_publish", bbox_publish_ms),
                    ("annotate", annotate_ms),
                    ("snapshot_encode", snapshot_encode_ms),
                    ("loop", loop_ms),
                ):
                    stage_totals_ms[name] += val
                    stage_max_ms[name] = max(stage_max_ms[name], val)
                    stage_counts[name] += 1

                elapsed = now - perf_t0
                if elapsed >= cfg_debug.performance_log_interval_seconds:
                    if isinstance(self.tracking_queue, LatestFrameSlot):
                        ov_drop, stale_drop = self.tracking_queue.pop_drop_counts()
                    else:
                        ov_drop, stale_drop = 0, 0
                    age_avg_ms = age_total_ms / age_count if age_count else 0.0
                    py_summary = " ".join(
                        f"{s}={stage_totals_ms[s] / stage_counts[s]:.1f}/{stage_max_ms[s]:.1f}ms"
                        if stage_counts[s]
                        else f"{s}=n/a"
                        for s in PERFORMANCE_STAGES
                    )
                    ds_snap = (
                        self._ds_metrics.pop_window_snapshot(self.camera.index, now)
                        if self._ds_metrics is not None
                        else None
                    )
                    if ds_snap is not None:
                        ds_summary = DeepStreamMetrics.format_stages(ds_snap)
                        log.info(
                            "Pipeline perf camera=%s frames=%d fps=%.2f src_fps=%.2f dec_fps=%.2f "
                            "ds_drop=%d/%d slot_drop=%d/%d age=%.1f/%.1fms bbox_ok=%d/%d ds=[%s] py=[%s]",
                            self.camera.code,
                            perf_frames,
                            perf_frames / elapsed if elapsed > 0 else 0.0,
                            ds_snap["src_fps"],
                            ds_snap["dec_fps"],
                            ds_snap["q_pgie_drop"],
                            ds_snap["q_main_drop"],
                            ov_drop,
                            stale_drop,
                            age_avg_ms,
                            age_max_ms,
                            bbox_publish_ok,
                            bbox_publish_count,
                            ds_summary,
                            py_summary,
                        )
                    else:
                        log.info(
                            "Pipeline perf camera=%s frames=%d fps=%.2f dropped=%d/%d age=%.1f/%.1fms bbox_ok=%d/%d stages=[%s]",
                            self.camera.code,
                            perf_frames,
                            perf_frames / elapsed if elapsed > 0 else 0.0,
                            ov_drop,
                            stale_drop,
                            age_avg_ms,
                            age_max_ms,
                            bbox_publish_ok,
                            bbox_publish_count,
                            py_summary,
                        )
                    perf_frames = 0
                    bbox_publish_count = 0
                    bbox_publish_ok = 0
                    age_total_ms = 0.0
                    age_max_ms = 0.0
                    age_count = 0
                    for s in PERFORMANCE_STAGES:
                        stage_totals_ms[s] = 0.0
                        stage_max_ms[s] = 0.0
                        stage_counts[s] = 0
                    perf_t0 = now
        finally:
            if debug_writer is not None:
                debug_writer.release()
            log.info("ThreadCrowdWorker stopped camera=%s", self.camera.code)

    def stop(self) -> None:
        self.is_active = False
