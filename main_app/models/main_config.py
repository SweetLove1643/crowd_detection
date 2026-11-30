"""Cấu hình chính: đọc resources/configs/main.yaml, ghi đè bằng .env / biến môi trường.

Mỗi khoá trong main.yaml có thể bị ghi đè bởi biến môi trường cùng tên
(vd ``MQTT_HOST``, ``VMS_S3_SECRET_KEY``, ``ZONE_ID``). Kiểu dữ liệu được ép theo
giá trị mặc định trong YAML (bool / int / float / str).
"""
import os
from typing import Any, Dict, Set

import yaml

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    def load_dotenv(*_args, **_kwargs) -> bool:
        return False

load_dotenv()

CONFIG_PATH = os.environ.get("MAIN_CONFIG", "resources/configs/main.yaml")
_TRUE = {"1", "true", "yes", "on"}


def _cast(raw: str, default: Any) -> Any:
    if isinstance(default, bool):
        return raw.strip().lower() in _TRUE
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    return raw


def load_settings(path: str = CONFIG_PATH) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    for key, default in list(data.items()):
        if key in os.environ:
            data[key] = _cast(os.environ[key], default)
    return data


class MainConfig:
    """Truy cập cấu hình dạng thuộc tính: ``mainConfig.MQTT_HOST``."""

    def __init__(self, path: str = CONFIG_PATH):
        for key, value in load_settings(path).items():
            setattr(self, key, value)

        self.CAMERA_SOURCE = str(getattr(self, "CAMERA_SOURCE", "mqtt") or "mqtt").strip().lower()
        self.CAMERA_FILE = str(getattr(self, "CAMERA_FILE", "resources/configs/cameras.yaml") or "").strip()
        self.CAMERA_GROUP = str(getattr(self, "CAMERA_GROUP", "") or "").strip()
        self.CAMERA_CODES = str(getattr(self, "CAMERA_CODES", "") or "").strip()

        self.MODULE = str(getattr(self, "MODULE", "CROWD_DETECTION") or "CROWD_DETECTION").strip().upper()
        self.ZONE_ID = str(getattr(self, "ZONE_ID", "") or "").strip()
        self.ORG_ID = int(getattr(self, "ORG_ID", 0) or 0)

        self.MQTT_HOST = str(getattr(self, "MQTT_HOST", "") or "").strip()
        self.MQTT_PORT = int(getattr(self, "MQTT_PORT", 19048) or 19048)
        self.MQTT_PATH = str(getattr(self, "MQTT_PATH", "/mqtt") or "/mqtt").strip()
        self.MQTT_USER = str(getattr(self, "MQTT_USER", "") or "")
        self.MQTT_PASS = str(getattr(self, "MQTT_PASS", "") or "")
        self.MQTT_CLIENT_ID = str(getattr(self, "MQTT_CLIENT_ID", "crowd-ds-edge") or "crowd-ds-edge").strip()
        self.MQTT_TLS_ENABLED = bool(getattr(self, "MQTT_TLS_ENABLED", False))

        self.VMS_S3_ENDPOINT = str(getattr(self, "VMS_S3_ENDPOINT", "") or "").strip()
        self.VMS_S3_BUCKET = str(getattr(self, "VMS_S3_BUCKET", "vms-captures") or "vms-captures").strip()
        self.VMS_S3_ACCESS_KEY = str(getattr(self, "VMS_S3_ACCESS_KEY", "") or "").strip()
        self.VMS_S3_SECRET_KEY = str(getattr(self, "VMS_S3_SECRET_KEY", "") or "").strip()

        self.EVENT_ENABLED = bool(getattr(self, "EVENT_ENABLED", True))
        self.IS_STREAM = bool(getattr(self, "IS_STREAM", False))
        self.STREAM_URL = str(getattr(self, "STREAM_URL", "") or "").strip()
        self.LOG_LEVEL = str(getattr(self, "LOG_LEVEL", "INFO") or "INFO").strip().upper()

    @property
    def camera_codes_filter(self) -> Set[str]:
        if not self.CAMERA_CODES:
            return set()
        return {code.strip() for code in self.CAMERA_CODES.split(",") if code.strip()}

    @property
    def has_mqtt_config(self) -> bool:
        return bool(self.MQTT_HOST and self.ZONE_ID)

    @property
    def has_s3_config(self) -> bool:
        return bool(self.VMS_S3_ENDPOINT and self.VMS_S3_BUCKET and self.VMS_S3_ACCESS_KEY)


mainConfig = MainConfig()
