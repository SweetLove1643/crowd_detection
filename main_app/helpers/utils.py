from pathlib import Path
from typing import List, Optional, Sequence

import cv2
import numpy as np


def foot_point_in_polygon(bbox: Sequence[float], polygon: Optional[list]) -> bool:
    """True nếu điểm giữa cạnh dưới bbox (vị trí chân người) nằm trong polygon.

    polygon rỗng / None => luôn True (không giới hạn vùng).
    """
    if not polygon:
        return True
    if len(polygon) < 3:
        return False
    x1, _, x2, y2 = bbox[:4]
    pts = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(pts, (float(x1 + x2) / 2.0, float(y2)), False) >= 0


def rgba_to_bgr(frame_rgba: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Chuyển frame RGBA (từ DeepStream NvBufSurface) sang BGR uint8 contiguous cho OpenCV."""
    if frame_rgba is None:
        return None
    bgr = cv2.cvtColor(frame_rgba, cv2.COLOR_RGBA2BGR)
    return np.ascontiguousarray(bgr)


def encode_jpeg(frame_bgr: Optional[np.ndarray], quality: int = 90) -> Optional[bytes]:
    if frame_bgr is None:
        return None
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok or buf is None or buf.size == 0:
        return None
    return buf.tobytes()


def prune_old_files(directory: Path, pattern: str, max_files: int) -> None:
    if max_files <= 0 or not directory.is_dir():
        return
    try:
        files = sorted(directory.glob(pattern), key=lambda p: p.stat().st_mtime)
        excess = len(files) - max_files
        for old_file in files[: max(0, excess)]:
            try:
                old_file.unlink(missing_ok=True)
            except OSError:
                pass
    except OSError:
        pass


def load_labels(path: str = "resources/ds/labels.txt") -> List[str]:
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]
