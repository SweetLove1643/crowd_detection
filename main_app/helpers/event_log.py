"""Log sự kiện theo ngày ra thư mục logs/ (mount ra host qua docker volume)."""
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

LOGS_ROOT = Path("logs")
EVENT_DIR = LOGS_ROOT / "event_logs"
FAILED_DIR = LOGS_ROOT / "event-error-payloads"
MQTT_DIR = LOGS_ROOT / "mqtt_logs"


def _append(directory: Path, line: str) -> None:
    try:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{datetime.now().strftime('%Y-%m-%d')}.log"
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{datetime.now().strftime('%H:%M:%S')} {line}\n")
    except Exception as exc:  # log lỗi không được làm sập pipeline
        print(f"[event_log] write failed: {exc}")


def log_post_event(
    camera_code: str,
    person_count: int,
    clusters_count: int,
    ok: bool,
    message: Optional[str] = None,
) -> None:
    status_str = "OK" if ok else "FAIL"
    detail = message or status_str
    _append(
        EVENT_DIR,
        f"camera={camera_code} people={person_count} clusters={clusters_count} status={status_str} {detail}",
    )


def save_failed_payload(payload: dict, error_message: Optional[str] = None) -> None:
    """Lưu payload gửi lỗi ra logs/ để tra cứu / gửi lại thủ công."""
    try:
        directory = FAILED_DIR / time.strftime("%Y-%m-%d")
        directory.mkdir(parents=True, exist_ok=True)
        event_id = payload.get("eventId") or payload.get("camera_code") or "unknown"
        filename = f"{event_id}_{int(time.time() * 1000)}.json"
        with open(directory / filename, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "payload": payload,
                    "error_message": error_message,
                    "datetime": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
                f,
                ensure_ascii=False,
            )
    except Exception as exc:
        print(f"[event_log] save failed payload error: {exc}")


def log_mqtt_message(topic: Optional[str], payload: Any, error: Optional[str] = None) -> None:
    if isinstance(payload, (bytes, bytearray)):
        payload = payload.decode("utf-8", errors="replace")
    elif not isinstance(payload, str):
        payload = json.dumps(payload, ensure_ascii=False)
    suffix = f" error={error}" if error else ""
    _append(MQTT_DIR, f"pid={os.getpid()} topic={topic} payload={payload}{suffix}")
