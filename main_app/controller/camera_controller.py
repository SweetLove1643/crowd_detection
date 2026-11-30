from queue import Queue
from typing import Callable, Optional, Union

from PyQt5 import QtCore

from ..helpers.ds_metrics import DeepStreamMetrics
from ..helpers.frame_slot import LatestFrameSlot
from ..helpers.log import tlog
from ..models import CameraConfig
from ..threads import ThreadCrowdWorker


class Camera(QtCore.QObject):
    """Thread xử lý nghiệp vụ đám đông riêng của một camera.

    tracking_queue nhận dữ liệu từ probe DeepStream (xem ds_controller.py).
    """

    def __init__(
        self,
        parent=None,
        camera_config: Optional[CameraConfig] = None,
        tracking_queue: Optional[Union[LatestFrameSlot, Queue]] = None,
        event_sink=None,
        mqtt_client_getter: Optional[Callable] = None,
        ds_metrics: Optional[DeepStreamMetrics] = None,
    ) -> None:
        super().__init__(parent)
        self.camera_config = camera_config
        tlog("capture", "Camera:", camera_config)
        self.thread_worker = ThreadCrowdWorker(
            self,
            camera_config=camera_config,
            tracking_queue=tracking_queue,
            mqtt_client_getter=mqtt_client_getter,
            ds_metrics=ds_metrics,
        )
        if event_sink is not None:
            # DirectConnection: slot chạy ngay trong thread worker và chỉ put vào Queue
            # (main thread bị chặn bởi GLib.MainLoop của DeepStream).
            self.thread_worker.sig_crowd.connect(event_sink, QtCore.Qt.DirectConnection)

    def start(self) -> None:
        self.thread_worker.start()

    def stop(self, timeout_ms: int = 5000) -> None:
        self.thread_worker.stop()
        self.thread_worker.wait(timeout_ms)
