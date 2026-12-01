"""Tích hợp Smart VMS qua MQTT over WebSockets:
- Subscribe danh sách camera động: smart_vms/cameras/zone/{ZONE_ID} (KHÔNG gửi getdevice)
- Reconcile thêm / xóa / cập nhật camera nóng vào DeepStreamPipeline
- Publish BBox realtime (QoS 0) & Crowd Event (QoS 1 sau khi upload S3)
"""
import json
import logging
import ssl
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import paho.mqtt.client as mqtt

from ..helpers.event_log import log_mqtt_message
from ..models import CrowdEvent, mainConfig, paramConfig
from .s3_storage import upload_snapshot_detailed

log = logging.getLogger("vms_mqtt")

_MQTT_PUBLISH_LOCK = threading.Lock()


def safe_json(raw: bytes) -> dict:
    if not raw or not raw.strip():
        return {}
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        log.warning("Payload MQTT không phải JSON, bỏ qua")
        return {}


@dataclass(frozen=True)
class VmsCamera:
    id: str
    code: str
    rtsp_url: str


class CameraManager:
    """So khớp danh sách camera nhận từ Smart VMS và gọi on_start / on_stop khi có thay đổi."""

    def __init__(
        self,
        on_start: Callable[[VmsCamera], None],
        on_stop: Callable[[str], None],
    ) -> None:
        self._lock = threading.Lock()
        self._cameras: dict[str, VmsCamera] = {}
        self._running: dict[str, VmsCamera] = {}
        self._initialized = False
        self.on_start = on_start
        self.on_stop = on_stop

    def get_camera(self, raw: bytes) -> None:
        cams = safe_json(raw=raw).get("cameras") or []
        enabled: dict[str, VmsCamera] = {}
        target_module = mainConfig.MODULE
        code_filter = mainConfig.camera_codes_filter

        for c in cams:
            if not isinstance(c, dict):
                continue
            raw_modules = c.get("ai_modules") or []
            if isinstance(raw_modules, str):
                raw_modules = [raw_modules]
            module_names = {str(item).strip().upper() for item in raw_modules}
            if target_module not in module_names:
                continue

            code = str(c.get("code") or "").strip()
            cam_id = str(c.get("id") or "").strip()
            if code_filter and code not in code_filter:
                continue

            restream_urls = c.get("restream_urls")
            rtsp_url = ""
            if isinstance(restream_urls, dict):
                rtsp_url = str(restream_urls.get(target_module) or "").strip()
            if not rtsp_url:
                rtsp_url = str(c.get("rtsp_url") or "").strip()

            if not code or not cam_id or not rtsp_url:
                log.warning(
                    "Bỏ qua camera thiếu thông tin (id/code/rtsp_url): code=%s",
                    code,
                )
                continue

            enabled[code] = VmsCamera(cam_id, code, rtsp_url)

        with self._lock:
            self._cameras = enabled
        log.debug("Camera bật module %s: %s", target_module, list(enabled))
        self._reconcile()

    def _reconcile(self) -> None:
        with self._lock:
            want_codes = set(self._cameras)
            running_codes = set(self._running)

            removed_codes = running_codes - want_codes
            added_codes = want_codes - running_codes
            changed_codes = {
                code
                for code in (want_codes & running_codes)
                if self._cameras[code] != self._running[code]
            }

            stop_codes = sorted(removed_codes | changed_codes)
            start_codes = sorted(added_codes | changed_codes)
            cameras_to_start = {code: self._cameras[code] for code in start_codes}

        for code in stop_codes:
            try:
                self.on_stop(code)
            except Exception:
                log.exception("on_stop failed for camera=%s", code)
            else:
                with self._lock:
                    self._running.pop(code, None)

        for code in start_codes:
            cam = cameras_to_start[code]
            try:
                self.on_start(cam)
            except Exception:
                log.exception("on_start failed for camera=%s", code)
            else:
                with self._lock:
                    self._running[code] = cam

        with self._lock:
            running_snapshot = sorted(self._running)
            cameras_snapshot = sorted(self._cameras)
            changed = bool(start_codes or stop_codes or not self._initialized)
            self._initialized = True

        if changed:
            log.info(
                "RECONCILE cameras=%s running=%s start=%s stop=%s",
                cameras_snapshot,
                running_snapshot,
                start_codes,
                stop_codes,
            )
        else:
            log.debug(
                "RECONCILE unchanged cameras=%s running=%s",
                cameras_snapshot,
                running_snapshot,
            )


def publish_bbox(
    client: Optional[mqtt.Client],
    cam_id: str,
    cam_code: str,
    detections: list[dict],
    hud_text: str,
    hud_color: str = "#22c55e",
) -> bool:
    """QoS 0, toạ độ bbox chuẩn hoá 0..1, gửi liên tục lên Web VMS."""
    if client is None or not client.is_connected():
        return False

    safe_cam_code = cam_code.translate(str.maketrans({"/": "_", "#": "_", "+": "_"}))
    topic = f"smart_vms/ai/bbox/{safe_cam_code}"
    msg = {
        "camera_code": cam_code,
        "camera_id": cam_id,
        "organization_id": int(mainConfig.ORG_ID),
        "ai_modules": mainConfig.MODULE,
        "timestamp": time.time(),
        "detections": detections,
        "hud": {
            "text": hud_text,
            "display_ms": 1000,
            "color": hud_color,
        },
    }

    try:
        payload_str = json.dumps(msg)
        with _MQTT_PUBLISH_LOCK:
            info = client.publish(topic, payload_str, qos=0)
        if info.rc != 0:
            log.debug("BBox publish rejected camera=%s topic=%s rc=%s", cam_code, topic, info.rc)
            return False
        return True
    except Exception:
        log.exception("BBox publish exception camera=%s topic=%s", cam_code, topic)
        return False


def publish_crowd_event(
    client: Optional[mqtt.Client],
    event: CrowdEvent,
) -> tuple[bool, str, Optional[dict]]:
    """Upload snapshot lên MinIO S3 trước, sau đó publish sự kiện MQTT QoS 1.

    Trả về (ok, message, payload_dict_or_none).
    """
    if client is None:
        return False, "MQTT client not initialized", None
    if not event.snapshot_jpg:
        return False, "Missing snapshot JPEG", None

    object_key, s3_err, _ = upload_snapshot_detailed(
        event.snapshot_jpg, event.camera_id, category="crowd"
    )
    if not object_key:
        return False, s3_err or "MinIO S3 snapshot upload failed", None

    payload = event.build_mqtt_payload(
        snapshot_url=object_key,
        module=mainConfig.MODULE,
        threshold=paramConfig.crowd.min_persons,
        medium_min=paramConfig.crowd.severity_medium_min_persons,
        high_min=paramConfig.crowd.severity_high_min_persons,
    )
    topic = f"smart_vms/ai_events/{mainConfig.MODULE}"

    try:
        payload_str = json.dumps(payload)
        with _MQTT_PUBLISH_LOCK:
            info = client.publish(topic, payload_str, qos=1)
        if info.rc != 0:
            return False, f"MQTT publish rejected rc={info.rc}", payload

        info.wait_for_publish(timeout=5)
        if not info.is_published():
            return False, "MQTT publish timeout", payload

        log.info(
            "MQTT crowd event broker-acknowledged camera=%s topic=%s clusters=%d object_key=%s",
            event.camera_code,
            topic,
            len(event.clusters),
            object_key,
        )
        return True, f"published ({object_key})", payload
    except Exception as exc:
        log.exception("MQTT crowd event exception camera=%s topic=%s", event.camera_code, topic)
        return False, f"MQTT publish exception: {exc!r}", payload


class VmsMqttService:
    """Quản lý kết nối MQTT WebSocket tới Smart VMS (loop_start non-blocking)."""

    def __init__(
        self,
        on_start: Optional[Callable[[VmsCamera], None]] = None,
        on_stop: Optional[Callable[[str], None]] = None,
        subscribe_cameras: bool = True,
    ) -> None:
        self.subscribe_cameras = subscribe_cameras
        self.topic_cameras = f"smart_vms/cameras/zone/{mainConfig.ZONE_ID}"
        self._reconcile_lock = threading.Lock()
        self.camera_manager = (
            CameraManager(on_start, on_stop)
            if (subscribe_cameras and on_start is not None and on_stop is not None)
            else None
        )
        self.client: Optional[mqtt.Client] = None

    def _build_client(self) -> mqtt.Client:
        try:
            c = mqtt.Client(
                mqtt.CallbackAPIVersion.VERSION2,
                client_id=mainConfig.MQTT_CLIENT_ID,
                transport="websockets",
            )
        except AttributeError:  # paho-mqtt < 2.0 fallback
            c = mqtt.Client(
                client_id=mainConfig.MQTT_CLIENT_ID,
                transport="websockets",
            )

        c.ws_set_options(path=mainConfig.MQTT_PATH)
        if mainConfig.MQTT_TLS_ENABLED:
            c.tls_set(cert_reqs=ssl.CERT_REQUIRED)
        if mainConfig.MQTT_USER:
            c.username_pw_set(mainConfig.MQTT_USER, mainConfig.MQTT_PASS)
        c.reconnect_delay_set(min_delay=1, max_delay=30)

        def _handle_camera_payload_async(payload: bytes) -> None:
            if self.camera_manager is None:
                return

            def _task() -> None:
                with self._reconcile_lock:
                    try:
                        self.camera_manager.get_camera(payload)
                    except Exception:
                        log.exception("Reconcile cameras failed")

            threading.Thread(
                target=_task,
                name="camera-reconcile",
                daemon=True,
            ).start()

        def on_connect(client, userdata, flags, reason_code, properties=None):
            log.info("MQTT connected: %s", reason_code)
            if reason_code != 0:
                log.error("MQTT connect failed: (%s)", reason_code)
                return
            if self.subscribe_cameras:
                rc, mid = client.subscribe(self.topic_cameras, qos=1)
                if rc == 0:
                    log.info("Subscribed camera topic=%s mid=%s", self.topic_cameras, mid)
                else:
                    log.error("Failed subscribe topic=%s rc=%s", self.topic_cameras, rc)

        def on_disconnect(client, userdata, flags, reason_code, properties=None):
            log.warning("MQTT disconnected: %s (auto-reconnecting)", reason_code)

        def on_message(client, userdata, msg):
            try:
                log_fn = (
                    log.info
                    if (msg.retain or msg.topic != self.topic_cameras)
                    else log.debug
                )
                log_fn(
                    "MQTT topic=%s qos=%s retained=%s bytes=%d",
                    msg.topic,
                    msg.qos,
                    msg.retain,
                    len(msg.payload),
                )
                log_mqtt_message(msg.topic, msg.payload)
                if msg.topic == self.topic_cameras:
                    _handle_camera_payload_async(msg.payload)
                else:
                    log.warning("Unhandled MQTT topic: %s", msg.topic)
            except Exception:
                log.exception("MQTT message processing error: %s", msg.topic)

        c.on_connect = on_connect
        c.on_disconnect = on_disconnect
        c.on_message = on_message
        return c

    def start(self) -> None:
        if not mainConfig.MQTT_HOST:
            log.warning("MQTT_HOST rỗng, bỏ qua kết nối Smart VMS MQTT")
            return
        if self.client is not None:
            return
        client = self._build_client()
        self.client = client
        client.connect_async(mainConfig.MQTT_HOST, mainConfig.MQTT_PORT, keepalive=30)
        client.loop_start()
        log.info(
            "VmsMqttService started (%s:%s%s, subscribe=%s)",
            mainConfig.MQTT_HOST,
            mainConfig.MQTT_PORT,
            mainConfig.MQTT_PATH,
            self.topic_cameras if self.subscribe_cameras else "none",
        )

    def stop(self) -> None:
        if self.client is None:
            return
        try:
            self.client.loop_stop()
            self.client.disconnect()
        except Exception:
            pass
        self.client = None
        log.info("VmsMqttService stopped")
