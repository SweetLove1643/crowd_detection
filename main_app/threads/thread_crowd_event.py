"""Gửi sự kiện CrowdEvent bất đồng bộ: upload ảnh MinIO S3 -> publish MQTT QoS 1."""
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Queue
from typing import Optional

from PyQt5 import QtCore

from ..helpers.event_log import log_post_event, save_failed_payload
from ..helpers.log import tlog
from ..models import CrowdEvent, mainConfig, paramConfig
from ..services.vms_mqtt import publish_crowd_event

log = logging.getLogger("thread_crowd_event")

_FAILED_PAYLOAD_SAVE_INTERVAL_S = 60.0


class ThreadCrowdEvent(QtCore.QThread):
    """Một thread dùng chung cho mọi camera, có ThreadPoolExecutor upload S3 song song."""

    def __init__(self, mqtt_client_getter=None, parent=None, max_workers: int = 4) -> None:
        super().__init__(parent=parent)
        self._mqtt_client_getter = mqtt_client_getter
        self._max_workers = max_workers
        self.is_active = False
        self.events: Queue = Queue(maxsize=500)
        self._save_lock = threading.Lock()
        self._failed_payload_last_saved: dict[tuple[str, str], float] = {}

    def _should_save_failed_payload(self, camera_code: str, msg: str) -> bool:
        """Throttle việc ghi JSON lỗi theo (camera_code, error_prefix) để tránh tràn ổ đĩa."""
        prefix = (msg or "unknown").split(":", 1)[0][:64]
        key = (camera_code, prefix)
        now = time.monotonic()
        with self._save_lock:
            last = self._failed_payload_last_saved.get(key)
            if last is not None and (now - last) < _FAILED_PAYLOAD_SAVE_INTERVAL_S:
                return False
            self._failed_payload_last_saved[key] = now
            return True

    def enqueue(self, event: CrowdEvent) -> None:
        """Slot nối với ThreadCrowdWorker.sig_crowd (DirectConnection)."""
        try:
            self.events.put_nowait(event)
        except Exception:
            tlog("event", f"Event queue full, drop event camera={event.camera_code}")
            if event.on_complete is not None:
                event.on_complete(event.track_ids, False)

    def _handle_event(self, event: CrowdEvent) -> None:
        ok = False
        msg = ""
        payload: Optional[dict] = None
        try:
            mqtt_client = self._mqtt_client_getter() if self._mqtt_client_getter else None
            is_dry_run = (
                not mainConfig.EVENT_ENABLED
                or mqtt_client is None
                or not mainConfig.has_s3_config
            )
            if is_dry_run:
                ok = True
                msg = "dry-run (EVENT_ENABLED=false or MQTT/S3 not configured)"
                log_post_event(
                    event.camera_code,
                    event.total_person_count,
                    len(event.clusters),
                    True,
                    msg,
                )
                return

            ok, msg, payload = publish_crowd_event(mqtt_client, event)
            log_post_event(
                event.camera_code,
                event.total_person_count,
                len(event.clusters),
                ok,
                msg,
            )
            if not ok:
                tlog("event", f"Publish failed camera={event.camera_code}: {msg}")
                if self._should_save_failed_payload(event.camera_code, msg):
                    fallback_payload = payload or event.build_mqtt_payload(
                        snapshot_url="",
                        module=mainConfig.MODULE,
                        threshold=paramConfig.crowd.min_persons,
                        medium_min=paramConfig.crowd.severity_medium_min_persons,
                        high_min=paramConfig.crowd.severity_high_min_persons,
                    )
                    save_failed_payload(fallback_payload, msg)
        except Exception as exc:
            log.exception("Unhandled error publishing crowd event camera=%s", event.camera_code)
            msg = f"exception: {exc!r}"
            ok = False
        finally:
            if event.on_complete is not None:
                try:
                    event.on_complete(event.track_ids, ok)
                except Exception:
                    log.exception("on_complete callback failed camera=%s", event.camera_code)

    def run(self) -> None:
        self.is_active = True
        with ThreadPoolExecutor(max_workers=self._max_workers, thread_name_prefix="crowd-pub") as pool:
            while self.is_active or not self.events.empty():
                try:
                    event = self.events.get(timeout=0.1)
                except Empty:
                    continue
                pool.submit(self._handle_event, event)

    def stop(self) -> None:
        self.is_active = False
