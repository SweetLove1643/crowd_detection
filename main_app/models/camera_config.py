"""Cấu hình một camera trong pipeline DeepStream."""
import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional
from urllib.parse import quote, unquote, urlsplit, urlunsplit


def normalize_rtsp_url(url: Optional[str]) -> Optional[str]:
    """Percent-encode user/pass trong URL RTSP để GStreamer parse đúng
    (mật khẩu có ký tự @ : # ...)."""
    if not url or "://" not in url:
        return url
    try:
        parsed = urlsplit(url)
    except ValueError:
        return url
    if parsed.scheme.lower() != "rtsp" or parsed.hostname is None:
        return url
    if parsed.username is None and parsed.password is None:
        return url

    username = quote(unquote(parsed.username or ""), safe="")
    password = quote(unquote(parsed.password or ""), safe="")
    hostname = parsed.hostname
    if ":" in hostname and not hostname.startswith("["):
        hostname = f"[{hostname}]"

    userinfo = username
    if parsed.password is not None:
        userinfo = f"{userinfo}:{password}"

    netloc = f"{userinfo}@{hostname}"
    if parsed.port is not None:
        netloc = f"{netloc}:{parsed.port}"
    return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))


@dataclass
class CameraConfig:
    index: int                      # slot trong pipeline (pad sink_<index> của nvstreammux)
    id: str                         # UUID hoặc ID camera
    code: str                       # mã camera dùng trong topic BBox, log, RTMP URL
    name: Optional[str] = None
    rtsp: Optional[str] = None
    group: Optional[str] = None
    roi: Optional[List[List[int]]] = None
    is_live: bool = True
    stream_enabled: bool = True
    needs_frame: bool = False       # Worker bật cờ này khi cần probe copy ảnh RGBA

    @classmethod
    def from_dict(cls, index: int, data: Dict[str, Any]) -> "CameraConfig":
        """Map bản ghi từ cameras.yaml (hoặc payload dict) sang CameraConfig."""
        cam_id = data.get("id") or data.get("code")
        cam_code = data.get("code") or cam_id
        return cls(
            index=index,
            id=str(cam_id).strip() if cam_id is not None else "",
            code=str(cam_code).strip() if cam_code is not None else "",
            name=str(data.get("name") or cam_code or cam_id or "").strip() or None,
            rtsp=normalize_rtsp_url(data.get("rtsp") or data.get("rtsp_url") or data.get("url")),
            group=data.get("group"),
            roi=data.get("roi"),
        )

    def __str__(self) -> str:
        info = asdict(self)
        info["rtsp"] = mask_rtsp(self.rtsp)
        return json.dumps(info, ensure_ascii=False)


def mask_rtsp(url: Optional[str]) -> Optional[str]:
    """Ẩn mật khẩu khi in log."""
    if not url or "@" not in url:
        return url
    try:
        parsed = urlsplit(url)
        if parsed.password is None:
            return url
        netloc = parsed.netloc.replace(f":{parsed.password}@", ":***@")
        return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))
    except ValueError:
        return url
