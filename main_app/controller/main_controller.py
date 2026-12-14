"""Điều phối toàn bộ hệ thống: Logging -> ThreadCrowdEvent -> DeepStreamPipeline -> Camera Source (MQTT / File)."""
import logging
import threading
from queue import Queue
from typing import Dict, Optional, Union

from PyQt5 import QtCore

from ..helpers.frame_slot import LatestFrameSlot
from ..helpers.log import setup_logging
from ..models import CameraConfig, mainConfig, paramConfig
from ..models.camera_config import normalize_rtsp_url
from ..services.camera_source import load_cameras_from_file
from ..services.vms_mqtt import VmsCamera, VmsMqttService
from ..threads import ThreadCrowdEvent
from .camera_controller import Camera
from .ds_controller import DeepStreamPipeline

log = logging.getLogger("main_controller")


class MainController(QtCore.QObject):
    """Khởi tạo: Logging -> Event thread -> DeepStreamPipeline -> MQTT/File cameras."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        setup_logging(mainConfig.LOG_LEVEL)

        self._lock = threading.Lock()
        self.max_batch_size = paramConfig.streammux.batch_size
        self._free_slots = list(range(self.max_batch_size))

        self.dict_queue: Dict[int, Union[LatestFrameSlot, Queue]] = {}
        self.dict_camera: Dict[str, Camera] = {}  # key = camera.code

        self.mqtt_service: Optional[VmsMqttService] = None
        self.thread_event = ThreadCrowdEvent(
            mqtt_client_getter=self._get_mqtt_client,
        )
        self.ds_controller = DeepStreamPipeline(
            cameras=[],
            dict_queue=self.dict_queue,
            max_batch_size=self.max_batch_size,
        )

        if mainConfig.CAMERA_SOURCE == "mqtt":
            self.mqtt_service = VmsMqttService(
                on_start=self._on_vms_camera_start,
                on_stop=self._on_vms_camera_stop,
                subscribe_cameras=True,
            )
        else:
            # Chế độ file: đọc cameras.yaml; nếu có MQTT_HOST vẫn kết nối để publish BBox/Event
            if mainConfig.MQTT_HOST:
                self.mqtt_service = VmsMqttService(subscribe_cameras=False)
            for cfg in load_cameras_from_file():
                self._attach_static_camera(cfg)

    def _get_mqtt_client(self):
        return self.mqtt_service.client if self.mqtt_service is not None else None

    def _allocate_slot(self) -> Optional[int]:
        if not self._free_slots:
            return None
        return self._free_slots.pop(0)

    def _release_slot(self, slot: int) -> None:
        if 0 <= slot < self.max_batch_size and slot not in self._free_slots:
            self._free_slots.append(slot)
            self._free_slots.sort()

    def _attach_static_camera(self, cfg: CameraConfig) -> None:
        with self._lock:
            slot = self._allocate_slot()
            if slot is None:
                log.warning(
                    "Vượt quá max_batch_size=%d, bỏ qua camera=%s",
                    self.max_batch_size,
                    cfg.code,
                )
                return
            cfg.index = slot
            q = LatestFrameSlot()
            self.dict_queue[slot] = q
            cam = Camera(
                camera_config=cfg,
                tracking_queue=q,
                event_sink=self.thread_event.enqueue,
                mqtt_client_getter=self._get_mqtt_client,
                ds_metrics=self.ds_controller.metrics,
            )
            self.dict_camera[cfg.code] = cam
            self.ds_controller.request_add_camera(cfg, q)

    def _on_vms_camera_start(self, vms_cam: VmsCamera) -> None:
        with self._lock:
            if vms_cam.code in self.dict_camera:
                return
            slot = self._allocate_slot()
            if slot is None:
                log.error(
                    "Không còn slot trống (max_batch_size=%d) để thêm camera=%s",
                    self.max_batch_size,
                    vms_cam.code,
                )
                raise RuntimeError(f"No free DeepStream slot for {vms_cam.code}")

            cfg = CameraConfig(
                index=slot,
                id=vms_cam.id,
                code=vms_cam.code,
                name=vms_cam.code,
                rtsp=normalize_rtsp_url(vms_cam.rtsp_url),
            )
            q = LatestFrameSlot()
            cam = Camera(
                camera_config=cfg,
                tracking_queue=q,
                event_sink=self.thread_event.enqueue,
                mqtt_client_getter=self._get_mqtt_client,
                ds_metrics=self.ds_controller.metrics,
            )
            self.dict_queue[slot] = q
            self.dict_camera[cfg.code] = cam

        cam.start()
        if not self.ds_controller.request_add_camera(cfg, q):
            cam.stop()
            with self._lock:
                self.dict_camera.pop(cfg.code, None)
                self.dict_queue.pop(slot, None)
                self._release_slot(slot)
            raise RuntimeError(f"Failed to add camera {cfg.code} into DeepStreamPipeline")

        log.info("STARTED DeepStream camera=%s slot=%d", cfg.code, slot)

    def _on_vms_camera_stop(self, code: str) -> None:
        with self._lock:
            cam = self.dict_camera.pop(code, None)
        if cam is None:
            log.warning("Không tìm thấy camera=%s để dừng", code)
            return

        slot = cam.camera_config.index
        try:
            self.ds_controller.request_remove_camera(slot, reason="stopped by VMS")
        finally:
            cam.stop()
            with self._lock:
                self.dict_queue.pop(slot, None)
                self._release_slot(slot)
        log.info("STOPPED DeepStream camera=%s slot=%d", code, slot)

    def start_pipeline(self) -> None:
        self.thread_event.start()
        with self._lock:
            static_cameras = list(self.dict_camera.values())
        for cam in static_cameras:
            cam.start()

        on_ready = self.mqtt_service.start if self.mqtt_service is not None else None
        try:
            self.ds_controller.run(on_ready=on_ready)  # chặn tới khi pipeline dừng
        finally:
            self.stop_pipeline()

    def request_stop(self) -> None:
        self.ds_controller.request_stop()

    def stop_pipeline(self) -> None:
        if self.mqtt_service is not None:
            self.mqtt_service.stop()

        with self._lock:
            cameras = list(self.dict_camera.values())
            self.dict_camera.clear()

        for cam in cameras:
            cam.stop()

        self.thread_event.stop()
        self.thread_event.wait(5000)
