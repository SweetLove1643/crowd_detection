"""Đọc danh sách camera tĩnh từ file YAML khi chạy chế độ CAMERA_SOURCE=file."""
from typing import List

import yaml

from ..helpers.log import tlog
from ..models import CameraConfig, mainConfig


def load_cameras_from_file(path: str | None = None) -> List[CameraConfig]:
    file_path = path or mainConfig.CAMERA_FILE
    with open(file_path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    raw = data.get("cameras", [])

    group = (mainConfig.CAMERA_GROUP or "").strip()
    code_filter = mainConfig.camera_codes_filter
    cameras: List[CameraConfig] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        if group and str(item.get("group") or "") != group:
            continue
        camera = CameraConfig.from_dict(len(cameras), item)
        if code_filter and camera.code not in code_filter:
            continue
        if not camera.id or not camera.rtsp:
            tlog("capture", f"Skip camera without id/rtsp: {item.get('id') or item.get('name')}")
            continue
        cameras.append(camera)

    tlog(
        "capture",
        f"Loaded {len(cameras)} cameras (source=file, group={group or '*'})",
    )
    return cameras
