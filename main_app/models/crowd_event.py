"""Sự kiện phát hiện đám đông (CrowdEvent) gửi lên MinIO S3 & MQTT Smart VMS."""
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Callable, List, Optional, Set

VN_TZ = timezone(timedelta(hours=7))


def calc_crowd_severity(person_count: int, medium_min: int = 5, high_min: int = 10) -> str:
    if person_count >= high_min:
        return "HIGH"
    if person_count >= medium_min:
        return "MEDIUM"
    return "LOW"


@dataclass
class CrowdEvent:
    camera_id: str
    camera_code: str
    clusters: List[dict]
    snapshot_jpg: Optional[bytes]
    track_ids: Set[int] = field(default_factory=set)
    on_complete: Optional[Callable[[Set[int], bool], None]] = None
    event_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: float = field(default_factory=time.time)

    @property
    def largest_cluster_count(self) -> int:
        return max((int(c.get("person_count", 0)) for c in self.clusters), default=0)

    @property
    def total_person_count(self) -> int:
        return sum(int(c.get("person_count", 0)) for c in self.clusters)

    def build_mqtt_payload(
        self,
        snapshot_url: str,
        module: str = "CROWD_DETECTION",
        threshold: int = 5,
        medium_min: int = 5,
        high_min: int = 10,
    ) -> dict:
        """Payload JSON chuẩn Smart VMS (smart_vms/ai_events/{MODULE})."""
        return {
            "ai_modules": module,
            "submodule_code": module,
            "camera_id": self.camera_id,
            "camera_code": self.camera_code,
            "event_time": datetime.now(VN_TZ).isoformat(timespec="seconds"),
            "event_type": "CROWD_DETECTION",
            "entity_type": "PERSON",
            "severity": calc_crowd_severity(self.largest_cluster_count, medium_min, high_min),
            "payload": {
                "type": "HIGH_DENSITY",
                "person_count": self.total_person_count,
                "threshold": int(threshold),
                "clusters": self.clusters,
            },
            "snapshot_url": snapshot_url,
        }
