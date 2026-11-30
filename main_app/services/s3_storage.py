"""Upload ảnh snapshot lên MinIO S3 (AWS SigV4, path-style, key theo giờ VN UTC+7)."""
import logging
import threading
import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from ..models import mainConfig

log = logging.getLogger("s3_storage")
VN_TZ = timezone(timedelta(hours=7))

_S3_CLIENT_LOCK = threading.Lock()
_s3_client = None
_PERMANENT_AUTH_CODES = {
    "SignatureDoesNotMatch",
    "AccessDenied",
    "InvalidAccessKeyId",
    "RequestTimeTooSkewed",
}


def reset_s3_client() -> None:
    """Đặt lại singleton S3 client (hữu ích khi đổi cấu hình hoặc unit test)."""
    global _s3_client
    with _S3_CLIENT_LOCK:
        _s3_client = None


def _get_s3_client():
    global _s3_client
    if _s3_client is not None:
        return _s3_client
    with _S3_CLIENT_LOCK:
        if _s3_client is None:
            base_cfg = dict(
                signature_version="s3v4",
                s3={"addressing_style": "path"},
                connect_timeout=5,
                read_timeout=15,
                retries={"max_attempts": 3, "mode": "standard"},
            )
            try:
                # botocore >= 1.36 mặc định "when_supported" gây SignatureDoesNotMatch trên MinIO
                cfg = Config(
                    **base_cfg,
                    request_checksum_calculation="when_required",
                    response_checksum_validation="when_required",
                )
            except TypeError:
                cfg = Config(**base_cfg)

            _s3_client = boto3.client(
                "s3",
                endpoint_url=mainConfig.VMS_S3_ENDPOINT,
                aws_access_key_id=mainConfig.VMS_S3_ACCESS_KEY,
                aws_secret_access_key=mainConfig.VMS_S3_SECRET_KEY,
                region_name="us-east-1",
                config=cfg,
            )
        return _s3_client


def upload_snapshot_detailed(
    jpg: bytes,
    camera_id: str,
    category: str = "crowd",
) -> tuple[Optional[str], Optional[str], bool]:
    """Upload JPEG lên MinIO S3.

    Trả về ``(object_key, error_detail, is_permanent_auth_error)``.
    ``object_key`` có dạng ``{category}/{YYYY-MM-DD}/camera_{camera_id}/{uuid}.jpg``.
    """
    if not mainConfig.has_s3_config:
        msg = "MinIO S3 chưa được cấu hình (VMS_S3_ENDPOINT / BUCKET / ACCESS_KEY)"
        log.error(msg)
        return None, msg, True
    try:
        s3_client = _get_s3_client()
        day = datetime.now(VN_TZ).strftime("%Y-%m-%d")
        key = f"{category}/{day}/camera_{camera_id}/{uuid.uuid4().hex}.jpg"
        s3_client.put_object(
            Bucket=mainConfig.VMS_S3_BUCKET,
            Key=key,
            Body=jpg,
            ContentType="image/jpeg",
        )
        log.info("S3 Snapshot uploaded camera=%s key=%s", camera_id, key)
        return key, None, False
    except ClientError as exc:
        err = exc.response.get("Error", {}) if hasattr(exc, "response") else {}
        code = str(err.get("Code") or "ClientError")
        msg = str(err.get("Message") or "")
        status = (
            exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            if hasattr(exc, "response")
            else None
        )
        is_auth = (status == 403) or (code in _PERMANENT_AUTH_CODES)
        log.error(
            "Upload ảnh MinIO S3 lỗi camera=%s code=%s http=%s msg=%s",
            camera_id,
            code,
            status,
            msg,
        )
        detail = f"S3 {code} (HTTP {status}): {msg}".strip()
        return None, detail, is_auth
    except Exception as exc:
        log.exception("Upload ảnh MinIO S3 lỗi camera=%s", camera_id)
        return None, f"S3 exception: {exc!r}", False


def upload_snapshot(jpg: bytes, camera_id: str, category: str = "crowd") -> Optional[str]:
    """Upload JPEG lên MinIO S3, trả về object_key hoặc None nếu lỗi."""
    object_key, _, _ = upload_snapshot_detailed(jpg, camera_id, category=category)
    return object_key
