"""Pipeline DeepStream (GStreamer) cho nhiều camera RTSP với hot-add/hot-remove từ MQTT Smart VMS.

    nvurisrcbin (slot 0..K) ─┐
                             ├─> nvstreammux (1280x720, fixed max_batch_size)
    ...                     ─┘        │
                                      v
                                   nvinfer (YOLO26, 1 class person)
                                      │
                                      v
                                   nvtracker (NvDCF / IOU)
                                      ├─> nvvideoconvert ─> RGBA ─> [probe] ─> fakesink
                                      └─> nvstreamdemux ─> RTMP (tuỳ chọn khi IS_STREAM=true)

Tối ưu cho GPU RTX A400 4GB VRAM:
- Cố định max_batch_size để không phải rebuild TensorRT engine khi thêm/xóa camera động.
- Smart frame copy: probe chỉ copy NvBufSurface khi camera đang có cụm người hoặc >= min_persons.
- Tự chữa lành 3 lớp: nvurisrcbin reconnect -> bus_call gỡ/thêm riêng camera lỗi -> watchdog 5s.
"""
import logging
import os
import re
import threading
import time
from queue import Queue
from typing import Callable, Dict, List, Optional, Union

import gi
gi.require_version('Gst', '1.0')
from gi.repository import GLib, Gst
import numpy as np
import pyds
from PyQt5.QtCore import QObject

from ..helpers.ds import get_surface_from_buffer
from ..helpers.ds_metrics import DeepStreamMetrics
from ..helpers.frame_slot import LatestFrameSlot
from ..models import CameraConfig, paramConfig
from ..models.camera_config import mask_rtsp
from .stream_controller import StreamOutputManager

logger = logging.getLogger("ds_controller")


def _log_pgie_engine_status(config_path: str) -> None:
    if not config_path or not os.path.isfile(config_path):
        return
    in_property = False
    raw_engine = ""
    with open(config_path, encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith(("#", ";")):
                continue
            if line.startswith("[") and line.endswith("]"):
                in_property = line[1:-1].strip().lower() == "property"
                continue
            if in_property and "=" in line:
                key, val = line.split("=", 1)
                if key.strip() == "model-engine-file":
                    raw_engine = val.strip()
                    break
    if not raw_engine:
        return
    cfg_dir = os.path.dirname(os.path.abspath(config_path))
    engine_path = os.path.normpath(
        raw_engine if os.path.isabs(raw_engine) else os.path.join(cfg_dir, raw_engine)
    )
    if os.path.isfile(engine_path) and os.path.getsize(engine_path) > 0:
        size_mb = os.path.getsize(engine_path) / (1024 * 1024)
        logger.info("PGIE engine ready: %s (%.1f MB)", engine_path, size_mb)
    else:
        logger.warning("PGIE engine not found at %s (DeepStream will build it once)", engine_path)

FrameQueue = Union[LatestFrameSlot, Queue]


def _extract_pts(gst_buffer) -> Optional[int]:
    if gst_buffer is None:
        return None
    pts = gst_buffer.pts
    if pts == Gst.CLOCK_TIME_NONE:
        return None
    return int(pts)


def _set_prop_if_exists(element, name: str, value) -> bool:
    if element is None or not hasattr(element, "find_property"):
        return False
    if element.find_property(name) is None:
        return False
    element.set_property(name, value)
    return True


class DeepStreamPipeline(QObject):
    def __init__(
        self,
        cameras: Optional[List[CameraConfig]] = None,
        dict_queue: Optional[Dict[int, FrameQueue]] = None,
        max_batch_size: Optional[int] = None,
        metrics: Optional[DeepStreamMetrics] = None,
    ) -> None:
        super().__init__()
        self.cameras = list(cameras or [])
        self.active_cameras: List[CameraConfig] = []
        self.dict_queue: Dict[int, FrameQueue] = dict_queue if dict_queue is not None else {}
        self.max_batch_size = max(1, int(max_batch_size or paramConfig.streammux.batch_size))
        self.number_sources = len(self.cameras)
        self.metrics: Optional[DeepStreamMetrics] = (
            metrics
            if metrics is not None
            else (DeepStreamMetrics() if paramConfig.debug.ds_metrics_enabled else None)
        )
        self._probed_decoders: Dict[int, set[int]] = {}

        self.camera_by_index: Dict[int, CameraConfig] = {c.index: c for c in self.cameras}
        self.source_bins: Dict[int, Gst.Bin] = {}
        self.source_sinkpads: Dict[int, Gst.Pad] = {}
        self.source_status: Dict[int, str] = {}
        self.source_retry_counts: Dict[int, int] = {}
        self.source_readd_timers: Dict[int, int] = {}
        self.source_last_activity: Dict[int, float] = {}
        self.source_watchdog_id: Optional[int] = None
        self.bus_loop = None
        self._loop_running = False
        self._stop_requested = False
        self._state_lock = threading.Lock()
        self.fatal_error = False

        self._class_ids = set(paramConfig.model.class_ids)
        self._min_confidence = float(paramConfig.model.min_confidence)
        self._crowd_min_persons = int(paramConfig.crowd.min_persons)

        # GStreamer elements
        self.pipeline = None
        self.streammux = None
        self.queue_pgie = None
        self.pgie = None
        self.tracker = None
        self.tracker_tee = None
        self.queue_main = None
        self.nvvidconv1 = None
        self.filter1 = None
        self.sink = None
        self.demux = None

        self.stream_output: Optional[StreamOutputManager] = None

    _SOURCE_NAME_PREFIXES = ("source-bin-",)
    _STREAM_BRANCH_NAME_PREFIXES = (
        "stream-sink-", "stream-flvmux-", "stream-enc-", "stream-parse-",
        "stream-caps-", "stream-conv-postosd-", "stream-osd-",
        "stream-rgba-caps-", "stream-conv-preosd-", "stream-queue-", "demux-tee-",
        "stream-valve-", "stream-identity-", "stream-muxq-",
    )

    def _parse_suffix_id(self, name: str, prefixes) -> Optional[int]:
        for prefix in prefixes:
            if name.startswith(prefix):
                try:
                    return int(name[len(prefix):])
                except ValueError:
                    return None
        return None

    def _classify_element(self, element):
        """Return (source_id, origin) where origin is 'source' or 'stream' or None."""
        current = element
        while current is not None:
            name = current.get_name() if hasattr(current, "get_name") else None
            if name:
                sid = self._parse_suffix_id(name, self._SOURCE_NAME_PREFIXES)
                if sid is not None:
                    return sid, "source"
                sid = self._parse_suffix_id(name, self._STREAM_BRANCH_NAME_PREFIXES)
                if sid is not None:
                    return sid, "stream"
            if not hasattr(current, "get_parent"):
                return None, None
            parent = current.get_parent()
            if parent is current:
                return None, None
            current = parent
        return None, None

    def _is_source_message(self, source_id: Optional[int]) -> bool:
        return source_id is not None and source_id in self.camera_by_index

    def _remove_readd_timer(self, source_id: int) -> None:
        timer_id = self.source_readd_timers.pop(source_id, None)
        if timer_id:
            GLib.source_remove(timer_id)

    def _mark_source_activity(self, source_id: int) -> None:
        self.source_last_activity[source_id] = time.time()

    def _get_source_idle_timeout(self) -> int:
        reconnect_timeout = int(paramConfig.reconnect.interval) * max(1, int(paramConfig.reconnect.attempts))
        return max(15, reconnect_timeout + int(paramConfig.reconnect.readd_delay) + 5)

    def _start_source_watchdog(self) -> None:
        if self.source_watchdog_id is not None:
            return
        self.source_watchdog_id = GLib.timeout_add_seconds(5, self._watch_source_activity)

    def _stop_source_watchdog(self) -> None:
        if self.source_watchdog_id is None:
            return
        GLib.source_remove(self.source_watchdog_id)
        self.source_watchdog_id = None

    def _watch_source_activity(self) -> bool:
        idle_timeout = self._get_source_idle_timeout()
        now = time.time()
        for source_id, status in list(self.source_status.items()):
            if status != "active":
                continue
            if source_id not in self.camera_by_index:
                continue
            last_activity = self.source_last_activity.get(source_id)
            if last_activity is None:
                continue
            idle_for = now - last_activity
            if idle_for < idle_timeout:
                continue
            logger.warning(
                "Source %s: no frames for %.1fs (threshold=%ss), forcing source recycle",
                source_id,
                idle_for,
                idle_timeout,
            )
            self._remove_source_with_policy(
                source_id, "source idle timeout", schedule_readd=True
            )
        for source_id, camera in list(self.camera_by_index.items()):
            if (
                source_id in self.source_bins
                or source_id in self.source_readd_timers
                or self.source_status.get(source_id) in {"removing", "offline"}
                or not self._is_valid_uri(camera.rtsp)
            ):
                continue
            logger.warning(
                "Source %s (%s): registered without active source bin or re-add timer, scheduling recovery",
                source_id,
                camera.code,
            )
            self.source_status[source_id] = "waiting_readd"
            self._schedule_source_readd(source_id)
        return True

    def _set_camera_live_flag(self, source_id: int, is_live: bool) -> None:
        camera = self.camera_by_index.get(source_id)
        if camera is not None:
            camera.is_live = is_live

    def _release_source_sinkpad(self, source_id: int) -> None:
        sinkpad = self.source_sinkpads.pop(source_id, None)
        if sinkpad is None:
            return
        try:
            peer = sinkpad.get_peer()
            if peer is not None:
                peer.unlink(sinkpad)
            sinkpad.send_event(Gst.Event.new_eos())
            sinkpad.send_event(Gst.Event.new_flush_stop(False))
        except Exception as exc:
            logger.warning("Source %s: failed during sink pad cleanup: %s", source_id, exc)
        self.streammux.release_request_pad(sinkpad)

    def _register_source(self, source_id: int, source_bin: Gst.Bin, sinkpad: Gst.Pad) -> None:
        self.source_bins[source_id] = source_bin
        self.source_sinkpads[source_id] = sinkpad
        self.source_status[source_id] = "active"
        self.source_retry_counts[source_id] = 0
        self._mark_source_activity(source_id)
        self._set_camera_live_flag(source_id, True)

    def _remove_source_with_policy(self, source_id: int, reason: str, schedule_readd: bool) -> None:
        if self.source_status.get(source_id) in {"removing", "waiting_readd"}:
            if not schedule_readd:
                self._remove_readd_timer(source_id)
                self.source_status[source_id] = "offline"
            return

        source_bin = self.source_bins.get(source_id)
        camera = self.camera_by_index.get(source_id)
        camera_label = camera.code if camera is not None else source_id
        logger.warning(
            "Source %s (%s): removing from pipeline (reason=%s)",
            source_id,
            camera_label,
            reason,
        )
        self.source_status[source_id] = "removing"

        if source_bin is not None:
            source_bin.set_state(Gst.State.NULL)

        self._release_source_sinkpad(source_id)

        if source_bin is not None:
            try:
                self.pipeline.remove(source_bin)
            except Exception as exc:
                logger.warning("Source %s: failed to remove source bin: %s", source_id, exc)
            self.source_bins.pop(source_id, None)

        self.source_status[source_id] = "waiting_readd" if schedule_readd else "offline"
        self.source_retry_counts[source_id] = 0
        self.source_last_activity.pop(source_id, None)
        self._probed_decoders.pop(source_id, None)
        if self.metrics is not None:
            self.metrics.reset_source(source_id)
        if not schedule_readd:
            self._set_camera_live_flag(source_id, False)
        if schedule_readd:
            self._schedule_source_readd(source_id)

    def _schedule_source_readd(self, source_id: int) -> None:
        self._remove_readd_timer(source_id)
        delay = max(1, int(paramConfig.reconnect.readd_delay))
        logger.info("Source %s: scheduling re-add in %ds", source_id, delay)
        timer_id = GLib.timeout_add_seconds(delay, self._readd_source, source_id)
        self.source_readd_timers[source_id] = timer_id

    def _attach_source_bin(self, source_id: int, camera: CameraConfig) -> bool:
        if self.pipeline is None or self.streammux is None:
            return False
        if source_id in self.source_bins:
            return True

        source_bin = self.create_source_bin(source_id, camera)
        if source_bin is None:
            return False

        self.pipeline.add(source_bin)
        sinkpad = self.streammux.request_pad_simple(f"sink_{source_id}")
        if sinkpad is None:
            logger.error("Source %s: failed to request streammux sink pad", source_id)
            self.pipeline.remove(source_bin)
            source_bin.set_state(Gst.State.NULL)
            return False

        srcpad = source_bin.get_static_pad("src")
        if srcpad is None or srcpad.link(sinkpad) != Gst.PadLinkReturn.OK:
            logger.error("Source %s: failed to link source bin to streammux", source_id)
            self.streammux.release_request_pad(sinkpad)
            self.pipeline.remove(source_bin)
            source_bin.set_state(Gst.State.NULL)
            return False

        self._attach_source_sinkpad_probe(source_id, sinkpad)
        source_bin.sync_state_with_parent()
        source_bin.set_state(Gst.State.PLAYING)
        self._register_source(source_id, source_bin, sinkpad)

        if self.stream_output is not None and self.stream_output.requires_stream_branch:
            try:
                self.stream_output.register_camera(camera)
                self.stream_output._remove_camera_branch(source_id)
                self.stream_output._link_demux_branch(source_id)
            except Exception as exc:
                logger.warning("Source %s: failed to link stream branch: %s", source_id, exc)
        return True

    def _readd_source(self, source_id: int) -> bool:
        self.source_readd_timers.pop(source_id, None)
        camera = self.camera_by_index.get(source_id)
        if camera is None:
            logger.info("Source %s: camera removed, skip re-add", source_id)
            self.source_status.pop(source_id, None)
            return False
        if self.pipeline is None or self.streammux is None:
            self.source_status[source_id] = "pipeline_missing"
            return False
        if source_id in self.source_bins:
            self.source_status[source_id] = "active"
            return False

        logger.info("Source %s (%s): re-adding source bin", source_id, camera.code)
        if not self._attach_source_bin(source_id, camera):
            self.source_status[source_id] = "waiting_readd"
            self._schedule_source_readd(source_id)
        return False

    # ---------- Dynamic camera API cho Smart VMS MQTT ----------
    def request_add_camera(self, camera: CameraConfig, queue_ref: FrameQueue) -> bool:
        """Thêm nóng camera vào pipeline đang chạy (thread-safe qua GLib.idle_add)."""
        if not self._is_valid_uri(camera.rtsp):
            logger.warning("Skipping camera %s: invalid URI %s", camera.code, mask_rtsp(camera.rtsp))
            return False

        done = threading.Event()
        result = {"ok": False}

        def _do_add() -> bool:
            try:
                self.camera_by_index[camera.index] = camera
                self.dict_queue[camera.index] = queue_ref
                self._remove_readd_timer(camera.index)
                ok = self._attach_source_bin(camera.index, camera)
                if ok and self.pipeline is not None:
                    self.pipeline.set_state(Gst.State.PLAYING)
                    self.number_sources = len(self.source_bins)
                result["ok"] = ok
            except Exception as exc:
                logger.error("Dynamic add camera failed code=%s: %s", camera.code, exc)
                result["ok"] = False
            finally:
                done.set()
            return False

        with self._state_lock:
            if not self._loop_running:
                self.camera_by_index[camera.index] = camera
                self.dict_queue[camera.index] = queue_ref
                if camera not in self.cameras:
                    self.cameras.append(camera)
                return True

        GLib.idle_add(_do_add)
        done.wait(timeout=30.0)
        return result["ok"]

    def request_remove_camera(self, source_id: int, reason: str = "stopped by VMS") -> bool:
        """Gỡ nóng camera khỏi pipeline đang chạy (thread-safe qua GLib.idle_add)."""
        done = threading.Event()
        result = {"ok": False}

        def _do_remove() -> bool:
            try:
                self._remove_readd_timer(source_id)
                self._remove_source_with_policy(source_id, reason, schedule_readd=False)
                if self.stream_output is not None:
                    self.stream_output._remove_camera_branch(source_id)
                    self.stream_output.unregister_camera(source_id)
                self.camera_by_index.pop(source_id, None)
                self.dict_queue.pop(source_id, None)
                self.source_status.pop(source_id, None)
                self.number_sources = len(self.source_bins)
                result["ok"] = True
            except Exception as exc:
                logger.error("Dynamic remove camera failed slot=%s: %s", source_id, exc)
                result["ok"] = False
            finally:
                done.set()
            return False

        with self._state_lock:
            if not self._loop_running:
                self.camera_by_index.pop(source_id, None)
                self.dict_queue.pop(source_id, None)
                self.cameras = [c for c in self.cameras if c.index != source_id]
                return True

        GLib.idle_add(_do_remove)
        done.wait(timeout=10.0)
        return result["ok"]

    def _handle_source_error(self, source_id: int, error_message: str, debug_message: str) -> None:
        status = self.source_status.get(source_id)
        if status != "active":
            return

        self.source_retry_counts[source_id] = self.source_retry_counts.get(source_id, 0) + 1
        err_type = (
            "decode"
            if re.search(r"decod|nvv4l2dec|h264parse|jpeg", f"{error_message} {debug_message}", re.I)
            else "rtsp_read"
        )
        self._log_cam_error(source_id, err_type, f"{error_message} | {debug_message}")
        logger.warning(
            "Source %s: terminal source error (%s | %s), scheduling full recycle",
            source_id,
            error_message,
            debug_message,
        )
        self._remove_source_with_policy(source_id, error_message, schedule_readd=True)

    def _handle_stream_branch_error(self, source_id: int, error_message: str, debug_message: str) -> None:
        if self.stream_output is None or not self.stream_output.requires_stream_branch:
            return
        if source_id not in self.camera_by_index:
            return
        self._log_cam_error(source_id, "encode", f"{error_message} | {debug_message}")
        if getattr(self, "_stream_rebuild_pending", None) is None:
            self._stream_rebuild_pending = set()
        if source_id in self._stream_rebuild_pending:
            return
        self._stream_rebuild_pending.add(source_id)

        def _do_rebuild() -> bool:
            try:
                self.stream_output._remove_camera_branch(source_id)
                self.stream_output._link_demux_branch(source_id)
            except Exception as exc:
                logger.warning("Source %s: stream branch rebuild failed: %s", source_id, exc)
            finally:
                self._stream_rebuild_pending.discard(source_id)
            return False

        GLib.timeout_add_seconds(2, _do_rebuild)

    def _log_cam_error(self, source_id: int, error_type: str, reason: str) -> None:
        camera = self.camera_by_index.get(source_id)
        if camera is None:
            return
        cleaned = re.sub(r"\s+", " ", str(reason).strip())[:200]
        logger.warning("[CAM_ERROR] camera=%s type=%s reason=%r", camera.code, error_type, cleaned)

    def _is_valid_uri(self, uri: Optional[str]) -> bool:
        if not uri:
            return False
        return uri.startswith(("rtsp://", "rtmp://", "file://"))

    def tiler_sink_pad_buffer_probe(self, pad, info, u_data):
        """Probe sau tracker: đọc object meta, chỉ copy NvBufSurface khi cần snapshot/debug."""
        gst_buffer = info.get_buffer()
        if not gst_buffer:
            return Gst.PadProbeReturn.OK

        batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
        if not batch_meta:
            return Gst.PadProbeReturn.OK

        force_debug_frame = paramConfig.debug.video_enabled or paramConfig.debug.frame_save_enabled
        frame_w = paramConfig.streammux.width
        frame_h = paramConfig.streammux.height
        captured_at = time.monotonic()

        l_frame = batch_meta.frame_meta_list
        while l_frame is not None:
            try:
                frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
            except StopIteration:
                break

            detections = []
            qualifying_count = 0
            l_obj = frame_meta.obj_meta_list
            while l_obj is not None:
                obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
                rect = obj_meta.rect_params
                conf = float(obj_meta.confidence)
                cls_id = int(obj_meta.class_id)
                if cls_id in self._class_ids and conf >= self._min_confidence:
                    qualifying_count += 1
                detections.append(
                    {
                        "track_id": int(obj_meta.object_id),
                        "bbox": [
                            max(0, int(rect.left)),
                            max(0, int(rect.top)),
                            int(min(rect.left + rect.width, frame_w)),
                            int(min(rect.top + rect.height, frame_h)),
                        ],
                        "confidence": conf,
                        "class_id": cls_id,
                    }
                )
                l_obj = l_obj.next

            pad_idx = frame_meta.pad_index
            self._mark_source_activity(pad_idx)
            queue_ref = self.dict_queue.get(pad_idx)
            can_push = (
                queue_ref is not None
                and (isinstance(queue_ref, LatestFrameSlot) or queue_ref.empty())
            )
            copy_ms = 0.0
            if can_push:
                camera = self.camera_by_index.get(pad_idx)
                needs_copy = (
                    force_debug_frame
                    or (camera is not None and camera.needs_frame)
                    or qualifying_count >= self._crowd_min_persons
                )
                frame_copy = None
                if needs_copy:
                    t_copy = time.perf_counter()
                    surface = get_surface_from_buffer(gst_buffer, frame_meta.batch_id)
                    frame_copy = np.array(surface, copy=True, order="C")
                    copy_ms = (time.perf_counter() - t_copy) * 1000.0
                queue_ref.put(
                    {
                        "detections": detections,
                        "frame": frame_copy,
                        "frame_size": [frame_w, frame_h],
                        "captured_at": captured_at,
                    }
                )
            if self.metrics is not None:
                self.metrics.on_probe_out(
                    int(pad_idx),
                    int(frame_meta.frame_num),
                    copy_ms=copy_ms,
                    now=captured_at,
                )

            try:
                l_frame = l_frame.next
            except StopIteration:
                break

        return Gst.PadProbeReturn.OK

    def bus_call(self, bus, message, loop):
        t = message.type
        if t == Gst.MessageType.EOS:
            source_id, _ = self._classify_element(message.src)
            if self._is_source_message(source_id):
                logger.info("Source %s: EOS received", source_id)
            else:
                logger.info("Pipeline EOS received")
        elif t == Gst.MessageType.WARNING:
            err, debug = message.parse_warning()
            logger.warning("Gst warning: %s (%s)", err, debug)
        elif t == Gst.MessageType.ERROR:
            err, debug = message.parse_error()
            source_id, origin = self._classify_element(message.src)
            if origin == "source":
                if self._is_source_message(source_id):
                    self._handle_source_error(source_id, str(err), debug or "")
                else:
                    logger.debug("Ignoring late source error for removed slot=%s: %s", source_id, err)
            elif origin == "stream":
                if source_id in self.camera_by_index:
                    self._handle_stream_branch_error(source_id, str(err), debug or "")
                else:
                    logger.debug("Ignoring late stream error for removed slot=%s: %s", source_id, err)
            else:
                src_name = (
                    message.src.get_name()
                    if message.src is not None and hasattr(message.src, "get_name")
                    else "unknown"
                )
                logger.error("Gst core error (%s): %s (%s)", src_name, err, debug)
                if not self._stop_requested:
                    self.fatal_error = True
                    logger.error("Fatal core pipeline error; quitting main loop for clean restart")
                    loop.quit()
        elif t == Gst.MessageType.STATE_CHANGED:
            if message.src == self.pipeline:
                old_state, new_state, _ = message.parse_state_changed()
                logger.info("Pipeline state changed: %s -> %s", old_state.value_nick, new_state.value_nick)
        return True

    def cb_newpad(self, decodebin, decoder_src_pad, data) -> None:
        source_bin = data
        bin_ghost_pad = source_bin.get_static_pad("src")
        if not bin_ghost_pad or bin_ghost_pad.get_target():
            return
        if not bin_ghost_pad.set_target(decoder_src_pad):
            logger.error("Failed to link decoder src pad to source bin ghost pad")

    def _attach_decoder_in_probe(self, source_id: int, element) -> None:
        if self.metrics is None or element is None or not hasattr(element, "get_static_pad"):
            return
        seen = self._probed_decoders.setdefault(source_id, set())
        key = hash(element)
        if key in seen:
            return
        sinkpad = element.get_static_pad("sink")
        if sinkpad is None:
            return
        seen.add(key)

        def _on_dec_in(_pad, info, _u_data):
            self.metrics.on_decoder_in(source_id, _extract_pts(info.get_buffer()))
            return Gst.PadProbeReturn.OK

        sinkpad.add_probe(Gst.PadProbeType.BUFFER, _on_dec_in, None)

    def _attach_source_sinkpad_probe(self, source_id: int, sinkpad: Gst.Pad) -> None:
        if self.metrics is None or sinkpad is None:
            return

        def _on_dec_out(_pad, info, _u_data):
            self.metrics.on_decoder_out(source_id, _extract_pts(info.get_buffer()))
            return Gst.PadProbeReturn.OK

        sinkpad.add_probe(Gst.PadProbeType.BUFFER, _on_dec_out, None)

    def _make_batch_stage_probe(self, on_frame_fn):
        def _probe(_pad, info, _u_data):
            gst_buffer = info.get_buffer()
            if not gst_buffer or self.metrics is None:
                return Gst.PadProbeReturn.OK
            batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
            if not batch_meta:
                return Gst.PadProbeReturn.OK
            now = time.monotonic()
            l_frame = batch_meta.frame_meta_list
            while l_frame is not None:
                try:
                    frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
                except StopIteration:
                    break
                on_frame_fn(int(frame_meta.pad_index), int(frame_meta.frame_num), now)
                try:
                    l_frame = l_frame.next
                except StopIteration:
                    break
            return Gst.PadProbeReturn.OK

        return _probe

    def _configure_source_child(
        self, _bin, _sub_bin, element, source_id: Optional[int] = None
    ) -> None:
        """Ép latency & drop-on-latency trực tiếp lên rtspsrc / rtpjitterbuffer lồng bên trong."""
        _set_prop_if_exists(element, "latency", int(paramConfig.reconnect.rtsp_latency_ms))
        _set_prop_if_exists(element, "drop-on-latency", bool(paramConfig.reconnect.drop_on_latency))
        factory = element.get_factory() if hasattr(element, "get_factory") else None
        factory_name = factory.get_name() if factory is not None else ""
        if factory_name == "rtspsrc" and paramConfig.reconnect.rtsp_tcp:
            _set_prop_if_exists(element, "protocols", 4)
        if self.metrics is not None and source_id is not None and (
            "decoder" in factory_name
            or factory_name.startswith(("nvv4l2dec", "avdec_", "nvjpegdec"))
        ):
            self._attach_decoder_in_probe(source_id, element)

    def _make_leaky_queue(self, name: str) -> Optional[Gst.Element]:
        """Hàng đợi 1 buffer, leaky=2 (downstream) tự xả frame cũ nhất khi GPU chậm nhịp."""
        q = Gst.ElementFactory.make("queue", name)
        if q is None:
            return None
        _set_prop_if_exists(q, "max-size-buffers", 1)
        _set_prop_if_exists(q, "max-size-bytes", 0)
        _set_prop_if_exists(q, "max-size-time", 0)
        _set_prop_if_exists(q, "leaky", 2)
        return q

    def create_source_bin(self, index: int, camera: CameraConfig) -> Optional[Gst.Bin]:
        logger.info("Creating source bin %d (%s) URI=%s", index, camera.code, mask_rtsp(camera.rtsp))

        nbin = Gst.Bin.new(f"source-bin-{index}")
        if not nbin:
            return None

        uri_decode_bin = Gst.ElementFactory.make("nvurisrcbin", f"uri-decode-bin-{index}")
        if not uri_decode_bin:
            return None

        uri_decode_bin.set_property("uri", camera.rtsp)
        uri_decode_bin.set_property("rtsp-reconnect-interval", paramConfig.reconnect.interval)
        uri_decode_bin.set_property("rtsp-reconnect-attempts", paramConfig.reconnect.attempts)
        uri_decode_bin.set_property("drop-on-latency", paramConfig.reconnect.drop_on_latency)
        _set_prop_if_exists(uri_decode_bin, "latency", int(paramConfig.reconnect.rtsp_latency_ms))
        if paramConfig.reconnect.low_latency_mode:
            _set_prop_if_exists(uri_decode_bin, "low-latency-mode", True)
        if paramConfig.reconnect.rtsp_tcp:
            # 4 = RTP over TCP, chống mất gói H.265/POC
            _set_prop_if_exists(uri_decode_bin, "select-rtp-protocol", 4)
        _set_prop_if_exists(uri_decode_bin, "num-extra-surfaces", paramConfig.reconnect.num_extra_surfaces)

        try:
            uri_decode_bin.connect("deep-element-added", self._configure_source_child, index)
        except Exception:
            pass
        uri_decode_bin.connect(
            "pad-added",
            lambda db, pad, data: self.cb_newpad(db, pad, data),
            nbin,
        )
        Gst.Bin.add(nbin, uri_decode_bin)

        ghost_pad = Gst.GhostPad.new_no_target("src", Gst.PadDirection.SRC)
        if not ghost_pad:
            return None
        ghost_pad.set_active(True)
        if not nbin.add_pad(ghost_pad):
            return None
        return nbin

    def build_pipeline(self) -> bool:
        Gst.init(None)

        logger.info("Creating DeepStream Pipeline (max_batch_size=%d)...", self.max_batch_size)
        self.pipeline = Gst.Pipeline()
        if not self.pipeline:
            return False

        with self._state_lock:
            initial_cameras = list(self.cameras)
        self.active_cameras = [c for c in initial_cameras if self._is_valid_uri(c.rtsp)]
        self.number_sources = len(self.active_cameras)
        self.stream_output = StreamOutputManager(self.pipeline, None, self.active_cameras)

        self.streammux = Gst.ElementFactory.make("nvstreammux", "Stream-muxer")
        self.queue_pgie = self._make_leaky_queue("queue-pgie")
        self.pgie = Gst.ElementFactory.make("nvinfer", "primary-inference")
        self.tracker = Gst.ElementFactory.make("nvtracker", "tracker")
        self.queue_main = self._make_leaky_queue("queue-main")
        self.nvvidconv1 = Gst.ElementFactory.make("nvvideoconvert", "convertor1")
        self.filter1 = Gst.ElementFactory.make("capsfilter", "filter1")
        self.sink = Gst.ElementFactory.make("fakesink", "fakesink")

        if any(
            elem is None
            for elem in (
                self.streammux,
                self.queue_pgie,
                self.pgie,
                self.tracker,
                self.queue_main,
                self.nvvidconv1,
                self.filter1,
                self.sink,
            )
        ):
            logger.error("Unable to create core DeepStream elements")
            return False

        if self.stream_output.requires_stream_branch:
            self.tracker_tee = Gst.ElementFactory.make("tee", "tracker-tee")
            self.demux = Gst.ElementFactory.make("nvstreamdemux", "stream-demuxer")
            if self.tracker_tee is None or self.demux is None:
                return False
            self.stream_output.demux = self.demux

        self.filter1.set_property(
            "caps", Gst.Caps.from_string("video/x-raw(memory:NVMM), format=RGBA")
        )
        _set_prop_if_exists(self.sink, "sync", False)
        _set_prop_if_exists(self.sink, "async", False)
        _set_prop_if_exists(self.sink, "qos", False)
        _set_prop_if_exists(self.sink, "max-lateness", -1)

        # StreamMux: giữ cố định max_batch_size để hỗ trợ hot-add/remove camera không cần rebuild engine
        self.streammux.set_property("live-source", 1)
        self.streammux.set_property("width", paramConfig.streammux.width)
        self.streammux.set_property("height", paramConfig.streammux.height)
        self.streammux.set_property("batch-size", self.max_batch_size)
        self.streammux.set_property("batched-push-timeout", paramConfig.streammux.batched_push_timeout)
        _set_prop_if_exists(self.streammux, "buffer-pool-size", paramConfig.streammux.buffer_pool_size)
        _set_prop_if_exists(self.streammux, "drop-pipeline-eos", True)
        _set_prop_if_exists(self.streammux, "attach-sys-ts", bool(paramConfig.streammux.attach_sys_ts))
        _set_prop_if_exists(self.streammux, "sync-inputs", bool(paramConfig.streammux.sync_inputs))
        _set_prop_if_exists(self.streammux, "max-latency", 0)

        # PGIE (YOLO26): luôn giữ batch-size = max_batch_size
        self.pgie.set_property("config-file-path", paramConfig.streammux.config_file_path)
        pgie_batch_size = self.pgie.get_property("batch-size")
        if pgie_batch_size != self.max_batch_size:
            logger.info("Setting pgie batch-size=%d (was %s)", self.max_batch_size, pgie_batch_size)
            self.pgie.set_property("batch-size", self.max_batch_size)
        _log_pgie_engine_status(paramConfig.streammux.config_file_path)

        # Tracker
        for key, value in {
            "tracker-width": paramConfig.tracker.tracker_width,
            "tracker-height": paramConfig.tracker.tracker_height,
            "gpu-id": paramConfig.tracker.gpu_id,
            "ll-lib-file": paramConfig.tracker.ll_lib_file,
            "ll-config-file": paramConfig.tracker.ll_config_file,
        }.items():
            self.tracker.set_property(key, value)

        # CUDA Unified Memory cho GPU dGPU (RTX A400) để Python đọc được NvBufSurface khi cần snapshot
        mem_type = int(pyds.NVBUF_MEM_CUDA_UNIFIED)
        self.streammux.set_property("nvbuf-memory-type", mem_type)
        self.nvvidconv1.set_property("nvbuf-memory-type", mem_type)

        self.pipeline.add(self.streammux)
        self.pipeline.add(self.queue_pgie)
        self.pipeline.add(self.pgie)
        self.pipeline.add(self.tracker)
        if self.tracker_tee is not None:
            self.pipeline.add(self.tracker_tee)
        self.pipeline.add(self.queue_main)
        self.pipeline.add(self.nvvidconv1)
        self.pipeline.add(self.filter1)
        self.pipeline.add(self.sink)
        if self.demux is not None:
            self.pipeline.add(self.demux)

        # Gắn các camera ban đầu (nếu có; ở chế độ MQTT có thể là 0 và hot-add sau)
        for camera in self.active_cameras:
            source_bin = self.create_source_bin(camera.index, camera)
            if not source_bin:
                continue
            self.pipeline.add(source_bin)
            sinkpad = self.streammux.request_pad_simple(f"sink_{camera.index}")
            srcpad = source_bin.get_static_pad("src")
            if sinkpad and srcpad and srcpad.link(sinkpad) == Gst.PadLinkReturn.OK:
                self._attach_source_sinkpad_probe(camera.index, sinkpad)
                self._register_source(camera.index, source_bin, sinkpad)
            else:
                logger.error("Failed to link initial camera slot=%s", camera.index)

        if not self.streammux.link(self.queue_pgie):
            logger.error("Failed to link streammux to queue_pgie")
            return False
        if not self.queue_pgie.link(self.pgie):
            logger.error("Failed to link queue_pgie to pgie")
            return False
        if not self.pgie.link(self.tracker):
            logger.error("Failed to link pgie to tracker")
            return False

        if self.stream_output.requires_stream_branch:
            if not self.tracker.link(self.tracker_tee):
                return False
            tee_pad_main = self.tracker_tee.request_pad(self.tracker_tee.get_pad_template("src_%u"), None, None)
            tee_pad_stream = self.tracker_tee.request_pad(self.tracker_tee.get_pad_template("src_%u"), None, None)
            if tee_pad_main is None or tee_pad_stream is None:
                return False
            if tee_pad_main.link(self.queue_main.get_static_pad("sink")) != Gst.PadLinkReturn.OK:
                return False
            if tee_pad_stream.link(self.demux.get_static_pad("sink")) != Gst.PadLinkReturn.OK:
                return False
        else:
            if not self.tracker.link(self.queue_main):
                return False

        if not self.queue_main.link(self.nvvidconv1):
            return False
        if not self.nvvidconv1.link(self.filter1):
            return False
        if not self.filter1.link(self.sink):
            return False

        self.stream_output.attach_camera_branches()
        self.stream_output.setup()
        return True

    def request_stop(self) -> None:
        self._stop_requested = True
        if self.bus_loop is not None and self._loop_running:
            GLib.idle_add(self.bus_loop.quit)

    def run(self, on_ready: Optional[Callable[[], None]] = None) -> None:
        self.fatal_error = False
        if not self.build_pipeline():
            return

        loop = GLib.MainLoop()
        self.bus_loop = loop
        bus = self.pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message", self.bus_call, loop)

        main_probe_pad = self.filter1.get_static_pad("src")
        if main_probe_pad:
            main_probe_pad.add_probe(
                Gst.PadProbeType.BUFFER,
                lambda pad, info, u_data: self.tiler_sink_pad_buffer_probe(pad, info, u_data),
                None,
            )

        if self.metrics is not None:
            for elem, pad_name, fn in (
                (self.streammux, "src", self.metrics.on_mux_out),
                (self.pgie, "sink", self.metrics.on_pgie_in),
                (self.pgie, "src", self.metrics.on_pgie_out),
                (self.tracker, "src", self.metrics.on_tracker_out),
            ):
                p = elem.get_static_pad(pad_name) if elem is not None else None
                if p is not None:
                    p.add_probe(Gst.PadProbeType.BUFFER, self._make_batch_stage_probe(fn), None)

        if self.source_bins:
            logger.info("Starting pipeline (PLAYING)...")
            self.pipeline.set_state(Gst.State.PLAYING)
        else:
            logger.info("Pipeline initialized (waiting for dynamic cameras via Smart VMS MQTT)...")
            self.pipeline.set_state(Gst.State.READY)

        with self._state_lock:
            self._loop_running = True
            pending_cameras = [
                cam
                for sid, cam in sorted(self.camera_by_index.items())
                if sid not in self.source_bins and self._is_valid_uri(cam.rtsp)
            ]

        if pending_cameras:
            for cam in pending_cameras:
                logger.info(
                    "Attaching camera queued during pipeline startup: slot=%d code=%s",
                    cam.index,
                    cam.code,
                )
                if not self._attach_source_bin(cam.index, cam):
                    self.source_status[cam.index] = "waiting_readd"
                    self._schedule_source_readd(cam.index)
            self.number_sources = len(self.source_bins)
            logger.info("Starting pipeline (PLAYING)...")
            self.pipeline.set_state(Gst.State.PLAYING)

        self._start_source_watchdog()
        if on_ready is not None:
            def _invoke_on_ready() -> bool:
                if not self._stop_requested:
                    try:
                        on_ready()
                    except Exception:
                        logger.exception("on_ready callback failed")
                return False

            GLib.idle_add(_invoke_on_ready)

        try:
            if not self._stop_requested:
                loop.run()
        except Exception as exc:
            logger.exception("Error in DeepStream main loop: %s", exc)
        finally:
            with self._state_lock:
                self._loop_running = False
            logger.info("Exiting DeepStream pipeline...")
            self._stop_source_watchdog()
            for source_id in list(self.source_readd_timers):
                self._remove_readd_timer(source_id)
            self.pipeline.set_state(Gst.State.NULL)
            if self.stream_output is not None:
                self.stream_output.shutdown()
