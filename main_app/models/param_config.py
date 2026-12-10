"""Tham số pipeline DeepStream + thuật toán phát hiện đám đông: đọc resources/param_config.yaml."""
import os
from dataclasses import dataclass
from typing import List

import yaml

PARAM_CONFIG_PATH = os.environ.get("PARAM_CONFIG", "resources/param_config.yaml")


@dataclass
class ModelConfig:
    class_ids: List[int]
    min_confidence: float


@dataclass
class StreamMuxConfig:
    width: int
    height: int
    batch_size: int
    buffer_pool_size: int
    batched_push_timeout: int
    config_file_path: str
    sync_inputs: bool = False
    attach_sys_ts: bool = True


@dataclass
class TrackerConfig:
    tracker_width: int
    tracker_height: int
    gpu_id: int
    ll_lib_file: str
    ll_config_file: str


@dataclass
class ReconnectConfig:
    interval: int
    attempts: int
    drop_on_latency: bool
    readd_delay: int
    rtsp_tcp: bool = True
    num_extra_surfaces: int = 1
    rtsp_latency_ms: int = 100
    low_latency_mode: bool = False


@dataclass
class ProximityConfig:
    alpha: float
    y_scale: float
    length_mode: str


@dataclass
class CrowdConfig:
    min_persons: int
    persistence_seconds: float
    track_grace_seconds: float
    spatial_iou_threshold: float
    center_distance_ratio: float
    event_repeat_interval_seconds: float
    event_retry_delay_seconds: float
    bbox_padding_percent: float
    severity_medium_min_persons: int
    severity_high_min_persons: int
    overlap_merge_iou: float = 0.45
    overlap_merge_containment: float = 0.60


@dataclass
class BBoxConfig:
    publish_all_person: bool
    hold_seconds: float
    smoothing_alpha: float
    publish_max_fps: float = 10.0
    max_frame_age_seconds: float = 0.40
    min_display_seconds: float = 1.5


@dataclass
class DebugConfig:
    video_enabled: bool
    frame_save_enabled: bool
    video_fps: float
    frame_save_interval_seconds: float
    max_saved_frames: int
    max_saved_videos: int
    performance_log_interval_seconds: float
    cluster_log_interval_seconds: float
    ds_metrics_enabled: bool = True


@dataclass
class ParamConfig:
    model: ModelConfig
    streammux: StreamMuxConfig
    tracker: TrackerConfig
    reconnect: ReconnectConfig
    proximity: ProximityConfig
    crowd: CrowdConfig
    bbox: BBoxConfig
    debug: DebugConfig


def validate_param_config(cfg: ParamConfig) -> None:
    if not 0.0 <= cfg.model.min_confidence <= 1.0:
        raise ValueError("model.min_confidence must be in [0, 1]")
    if cfg.streammux.width <= 0 or cfg.streammux.height <= 0:
        raise ValueError("streammux.width and height must be > 0")
    if cfg.streammux.batch_size <= 0:
        raise ValueError("streammux.batch_size must be > 0")
    if cfg.proximity.alpha <= 0:
        raise ValueError("proximity.alpha must be > 0")
    if cfg.proximity.y_scale <= 0:
        raise ValueError("proximity.y_scale must be > 0")
    if cfg.proximity.length_mode not in {"max", "height"}:
        raise ValueError("proximity.length_mode must be 'max' or 'height'")
    if cfg.crowd.min_persons <= 0:
        raise ValueError("crowd.min_persons must be > 0")
    if cfg.crowd.persistence_seconds <= 0:
        raise ValueError("crowd.persistence_seconds must be > 0")
    if cfg.crowd.track_grace_seconds <= 0:
        raise ValueError("crowd.track_grace_seconds must be > 0")
    if cfg.crowd.event_repeat_interval_seconds <= 0:
        raise ValueError("crowd.event_repeat_interval_seconds must be > 0")
    if cfg.crowd.event_retry_delay_seconds <= 0:
        raise ValueError("crowd.event_retry_delay_seconds must be > 0")
    if cfg.crowd.bbox_padding_percent < 0:
        raise ValueError("crowd.bbox_padding_percent must not be negative")
    if not 0 < cfg.crowd.severity_medium_min_persons < cfg.crowd.severity_high_min_persons:
        raise ValueError("Require 0 < severity_medium_min_persons < severity_high_min_persons")
    if not 0.0 <= cfg.crowd.overlap_merge_iou <= 1.0:
        raise ValueError("crowd.overlap_merge_iou must be in [0, 1]")
    if not 0.0 <= cfg.crowd.overlap_merge_containment <= 1.0:
        raise ValueError("crowd.overlap_merge_containment must be in [0, 1]")
    if cfg.bbox.hold_seconds < 0:
        raise ValueError("bbox.hold_seconds must not be negative")
    if cfg.bbox.min_display_seconds < 0:
        raise ValueError("bbox.min_display_seconds must not be negative")
    if not 0.0 < cfg.bbox.smoothing_alpha <= 1.0:
        raise ValueError("bbox.smoothing_alpha must be in (0, 1]")
    if cfg.bbox.publish_max_fps < 0:
        raise ValueError("bbox.publish_max_fps must not be negative")
    if cfg.bbox.max_frame_age_seconds < 0:
        raise ValueError("bbox.max_frame_age_seconds must not be negative")
    if cfg.reconnect.rtsp_latency_ms < 0:
        raise ValueError("reconnect.rtsp_latency_ms must not be negative")
    if cfg.debug.video_fps <= 0:
        raise ValueError("debug.video_fps must be > 0")


def load_param_config(config_path: str = PARAM_CONFIG_PATH) -> ParamConfig:
    with open(config_path, encoding="utf-8") as file:
        config = yaml.safe_load(file)

    streammux_dict = dict(config["streammux"])
    max_batch_env = os.environ.get("MAX_BATCH_SIZE", "").strip()
    if max_batch_env:
        streammux_dict["batch_size"] = int(max_batch_env)

    cfg = ParamConfig(
        model=ModelConfig(**config["model"]),
        streammux=StreamMuxConfig(**streammux_dict),
        tracker=TrackerConfig(**config["tracker"]),
        reconnect=ReconnectConfig(**config["reconnect"]),
        proximity=ProximityConfig(**config["proximity"]),
        crowd=CrowdConfig(**config["crowd"]),
        bbox=BBoxConfig(**config["bbox"]),
        debug=DebugConfig(**config["debug"]),
    )
    validate_param_config(cfg)
    return cfg


paramConfig = load_param_config()
