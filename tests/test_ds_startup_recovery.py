"""Unit tests cho race condition khởi động, orphan watchdog & fatal core error (chạy trên Windows không cần GPU/pyds/gi)."""
from __future__ import annotations

import importlib.util
import sys
import threading
import types
import unittest
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class _FakePad:
    def __init__(self, name: str = "pad", peer=None) -> None:
        self._name = name
        self._peer = peer
        self.probes = []

    def link(self, sinkpad):
        sinkpad._peer = self
        self._peer = sinkpad
        return 0  # Gst.PadLinkReturn.OK

    def unlink(self, sinkpad):
        self._peer = None
        sinkpad._peer = None

    def get_peer(self):
        return self._peer

    def add_probe(self, _ptype, fn, u_data):
        self.probes.append((fn, u_data))
        return len(self.probes)

    def send_event(self, _ev):
        return True


class _FakeElement:
    def __init__(self, name: str = "elem", parent=None) -> None:
        self._name = name
        self._parent = parent
        self.props: dict[str, object] = {}
        self.state = None
        self._pads: dict[str, _FakePad] = {"src": _FakePad("src"), "sink": _FakePad("sink")}

    def get_name(self) -> str:
        return self._name

    def get_parent(self):
        return self._parent

    def find_property(self, _name: str):
        return object()

    def set_property(self, name: str, val) -> None:
        self.props[name] = val

    def get_property(self, name: str):
        return self.props.get(name, 4)

    def get_static_pad(self, name: str) -> _FakePad:
        return self._pads.setdefault(name, _FakePad(name))

    def request_pad_simple(self, name: str) -> _FakePad:
        return self._pads.setdefault(name, _FakePad(name))

    def release_request_pad(self, _pad) -> None:
        pass

    def link(self, _other) -> bool:
        return True

    def set_state(self, state) -> None:
        self.state = state

    def sync_state_with_parent(self) -> None:
        pass


class _FakeBus:
    def __init__(self) -> None:
        self.handlers = []

    def add_signal_watch(self) -> None:
        pass

    def connect(self, _sig, fn, loop) -> None:
        self.handlers.append((fn, loop))


class _FakePipeline(_FakeElement):
    def __init__(self) -> None:
        super().__init__("pipeline0")
        self.children: list[_FakeElement] = []
        self.state_history: list[str] = []
        self._bus = _FakeBus()

    def add(self, elem) -> None:
        elem._parent = self
        self.children.append(elem)

    def remove(self, elem) -> None:
        if elem in self.children:
            self.children.remove(elem)
        elem._parent = None

    def get_bus(self) -> _FakeBus:
        return self._bus

    def set_state(self, state) -> None:
        super().set_state(state)
        self.state_history.append(str(state))


class _FakeGLibHarness:
    def __init__(self) -> None:
        self.idle_queue: list[tuple] = []
        self.timers: dict[int, tuple] = {}
        self._next_timer_id = 1
        self.main_loop_quit_called = False
        self.before_loop_run_hook = None

    def idle_add(self, fn, *args) -> int:
        self.idle_queue.append((fn, args))
        return 1

    def timeout_add_seconds(self, delay, fn, *args) -> int:
        tid = self._next_timer_id
        self._next_timer_id += 1
        self.timers[tid] = (delay, fn, args)
        return tid

    def source_remove(self, tid: int) -> bool:
        return self.timers.pop(tid, None) is not None

    def make_main_loop(self):
        harness = self

        class _MainLoop:
            def run(self_loop):
                while harness.idle_queue:
                    fn, args = harness.idle_queue.pop(0)
                    fn(*args)
                if harness.before_loop_run_hook is not None:
                    harness.before_loop_run_hook(self_loop)

            def quit(self_loop):
                harness.main_loop_quit_called = True

        return _MainLoop


def _build_isolated_ds_controller():
    pkg = "_isolated_ds_pkg"
    for k in list(sys.modules):
        if k == pkg or k.startswith(f"{pkg}."):
            del sys.modules[k]

    glib_harness = _FakeGLibHarness()

    fake_gi = types.ModuleType("gi")
    fake_gi.require_version = lambda *_a: None
    fake_repo = types.ModuleType("gi.repository")
    fake_glib = types.ModuleType("gi.repository.GLib")
    fake_glib.idle_add = glib_harness.idle_add
    fake_glib.timeout_add_seconds = glib_harness.timeout_add_seconds
    fake_glib.source_remove = glib_harness.source_remove
    fake_glib.MainLoop = glib_harness.make_main_loop()

    fake_gst = types.ModuleType("gi.repository.Gst")
    fake_gst.init = lambda *_a: None
    fake_gst.CLOCK_TIME_NONE = -1
    fake_gst.PadProbeReturn = types.SimpleNamespace(OK=1)
    fake_gst.PadProbeType = types.SimpleNamespace(BUFFER=1)
    fake_gst.PadLinkReturn = types.SimpleNamespace(OK=0)
    fake_gst.State = types.SimpleNamespace(NULL="NULL", READY="READY", PLAYING="PLAYING")
    fake_gst.MessageType = types.SimpleNamespace(
        EOS="EOS", WARNING="WARNING", ERROR="ERROR", STATE_CHANGED="STATE_CHANGED"
    )
    fake_gst.Event = types.SimpleNamespace(
        new_eos=lambda: "eos", new_flush_stop=lambda _b: "flush"
    )
    fake_gst.Caps = types.SimpleNamespace(from_string=lambda s: s)
    fake_gst.Bin = _FakeElement
    fake_gst.Element = _FakeElement
    fake_gst.Pad = _FakePad
    fake_gst.Pipeline = _FakePipeline
    fake_gst.ElementFactory = types.SimpleNamespace(
        make=lambda _kind, name: _FakeElement(name or _kind)
    )

    fake_repo.GLib = fake_glib
    fake_repo.Gst = fake_gst
    fake_gi.repository = fake_repo

    fake_pyds = types.ModuleType("pyds")
    fake_pyds.NVBUF_MEM_CUDA_UNIFIED = 3
    fake_pyds.gst_buffer_get_nvds_batch_meta = lambda _h: None

    fake_pyqt5 = types.ModuleType("PyQt5")
    fake_qtcore = types.ModuleType("PyQt5.QtCore")

    class _QObject:
        def __init__(self, parent=None):
            pass

    fake_qtcore.QObject = _QObject
    fake_pyqt5.QtCore = fake_qtcore

    saved = {}
    injected = {
        "gi": fake_gi,
        "gi.repository": fake_repo,
        "gi.repository.GLib": fake_glib,
        "gi.repository.Gst": fake_gst,
        "pyds": fake_pyds,
        "PyQt5": fake_pyqt5,
        "PyQt5.QtCore": fake_qtcore,
    }
    for name, mod in injected.items():
        saved[name] = sys.modules.get(name)
        sys.modules[name] = mod

    try:
        root_pkg = types.ModuleType(pkg)
        root_pkg.__path__ = [str(PROJECT_ROOT / "main_app")]
        sys.modules[pkg] = root_pkg

        helpers_pkg = types.ModuleType(f"{pkg}.helpers")
        helpers_pkg.__path__ = [str(PROJECT_ROOT / "main_app" / "helpers")]
        sys.modules[f"{pkg}.helpers"] = helpers_pkg

        ds_helper = types.ModuleType(f"{pkg}.helpers.ds")
        ds_helper.get_surface_from_buffer = lambda *_a: None
        sys.modules[f"{pkg}.helpers.ds"] = ds_helper

        for helper_name in ("ds_metrics", "frame_slot"):
            sp = importlib.util.spec_from_file_location(
                f"{pkg}.helpers.{helper_name}",
                PROJECT_ROOT / "main_app" / "helpers" / f"{helper_name}.py",
            )
            hm = importlib.util.module_from_spec(sp)
            sys.modules[f"{pkg}.helpers.{helper_name}"] = hm
            sp.loader.exec_module(hm)

        models_pkg = types.ModuleType(f"{pkg}.models")
        models_pkg.__path__ = [str(PROJECT_ROOT / "main_app" / "models")]
        sys.modules[f"{pkg}.models"] = models_pkg

        sp_cam = importlib.util.spec_from_file_location(
            f"{pkg}.models.camera_config",
            PROJECT_ROOT / "main_app" / "models" / "camera_config.py",
        )
        cam_mod = importlib.util.module_from_spec(sp_cam)
        sys.modules[f"{pkg}.models.camera_config"] = cam_mod
        sp_cam.loader.exec_module(cam_mod)

        @dataclass
        class _StubParamConfig:
            model: object = field(
                default_factory=lambda: types.SimpleNamespace(class_ids=[0], min_confidence=0.7)
            )
            streammux: object = field(
                default_factory=lambda: types.SimpleNamespace(
                    width=1280,
                    height=720,
                    batch_size=4,
                    buffer_pool_size=4,
                    batched_push_timeout=33000,
                    sync_inputs=False,
                    attach_sys_ts=True,
                    config_file_path="resources/ds/pgie_config_yolo26.txt",
                )
            )
            tracker: object = field(
                default_factory=lambda: types.SimpleNamespace(
                    tracker_width=640,
                    tracker_height=384,
                    gpu_id=0,
                    ll_lib_file="/tmp/libnvds.so",
                    ll_config_file="resources/ds/config_tracker_NvDCF_perf.yml",
                )
            )
            reconnect: object = field(
                default_factory=lambda: types.SimpleNamespace(
                    interval=5,
                    attempts=5,
                    drop_on_latency=True,
                    readd_delay=5,
                    rtsp_tcp=True,
                    num_extra_surfaces=1,
                    rtsp_latency_ms=50,
                    low_latency_mode=False,
                )
            )
            crowd: object = field(default_factory=lambda: types.SimpleNamespace(min_persons=5))
            debug: object = field(
                default_factory=lambda: types.SimpleNamespace(
                    video_enabled=False,
                    frame_save_enabled=False,
                    ds_metrics_enabled=False,
                )
            )

        models_pkg.CameraConfig = cam_mod.CameraConfig
        models_pkg.paramConfig = _StubParamConfig()

        ctrl_pkg = types.ModuleType(f"{pkg}.controller")
        ctrl_pkg.__path__ = [str(PROJECT_ROOT / "main_app" / "controller")]
        sys.modules[f"{pkg}.controller"] = ctrl_pkg

        stream_mod = types.ModuleType(f"{pkg}.controller.stream_controller")

        class _StubStreamOutputManager:
            requires_stream_branch = False

            def __init__(self, *_a, **_kw):
                pass

            def attach_camera_branches(self):
                pass

            def setup(self):
                pass

            def shutdown(self):
                pass

        stream_mod.StreamOutputManager = _StubStreamOutputManager
        sys.modules[f"{pkg}.controller.stream_controller"] = stream_mod

        sp_ds = importlib.util.spec_from_file_location(
            f"{pkg}.controller.ds_controller",
            PROJECT_ROOT / "main_app" / "controller" / "ds_controller.py",
        )
        ds_mod = importlib.util.module_from_spec(sp_ds)
        sys.modules[f"{pkg}.controller.ds_controller"] = ds_mod
        sp_ds.loader.exec_module(ds_mod)
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev

    return ds_mod, cam_mod.CameraConfig, glib_harness


ds_mod, CameraConfig, glib_harness = _build_isolated_ds_controller()
DeepStreamPipeline = ds_mod.DeepStreamPipeline


class _FakeErrorMessage:
    def __init__(self, src_element, err_text: str, debug_text: str = "") -> None:
        self.type = ds_mod.Gst.MessageType.ERROR
        self.src = src_element
        self._err = err_text
        self._debug = debug_text

    def parse_error(self):
        return self._err, self._debug


class TestDsControllerStartupAndRecovery(unittest.TestCase):
    def setUp(self) -> None:
        glib_harness.idle_queue.clear()
        glib_harness.timers.clear()
        glib_harness.main_loop_quit_called = False
        glib_harness.before_loop_run_hook = None

    @staticmethod
    def _make_cam(slot: int, code: str) -> CameraConfig:
        return CameraConfig(
            index=slot,
            id=f"id-{slot}",
            code=code,
            name=code,
            rtsp=f"rtsp://127.0.0.1:8554/{code}",
        )

    def _stub_attach_source_bin(self, ds: DeepStreamPipeline, attached: list[int]):
        def _fake_attach(source_id: int, _camera: CameraConfig) -> bool:
            attached.append(source_id)
            fake_bin = _FakeElement(f"source-bin-{source_id}")
            fake_pad = _FakePad(f"sink_{source_id}")
            ds._register_source(source_id, fake_bin, fake_pad)
            return True

        ds._attach_source_bin = _fake_attach

    def test_camera_added_during_build_pipeline_is_attached_in_run(self):
        """Tái hiện race 2026-12-11 10:27:36: camera tới trong lúc build_pipeline() vẫn phải được gắn khi run()."""
        ds = DeepStreamPipeline(max_batch_size=4)
        attached: list[int] = []
        self._stub_attach_source_bin(ds, attached)

        orig_build = ds.build_pipeline
        cam0 = self._make_cam(0, "san-cot-co")
        cam1 = self._make_cam(1, "san-cot-co-huong-nha-tron")

        def _racy_build() -> bool:
            ok = orig_build()
            # Giả lập thread camera-reconcile thêm 2 camera đúng lúc build_pipeline() đang chạy (_loop_running=False)
            t = threading.Thread(
                target=lambda: (
                    ds.request_add_camera(cam0, object()),
                    ds.request_add_camera(cam1, object()),
                )
            )
            t.start()
            t.join()
            return ok

        ds.build_pipeline = _racy_build

        ready_states: list[bool] = []
        ds.run(on_ready=lambda: ready_states.append(ds._loop_running))

        self.assertEqual(attached, [0, 1])
        self.assertEqual(sorted(ds.source_bins.keys()), [0, 1])
        self.assertEqual(ds.source_status[0], "active")
        self.assertEqual(ds.source_status[1], "active")
        self.assertIn("PLAYING", ds.pipeline.state_history)
        self.assertEqual(ready_states, [True])

    def test_camera_removed_before_loop_running_is_not_attached(self):
        """Camera bị gỡ trước khi loop chạy thì không được gắn khi run()."""
        ds = DeepStreamPipeline(max_batch_size=4)
        attached: list[int] = []
        self._stub_attach_source_bin(ds, attached)

        cam0 = self._make_cam(0, "cam-temp")
        self.assertTrue(ds.request_add_camera(cam0, object()))
        self.assertTrue(ds.request_remove_camera(0, reason="stopped before run"))

        ds.run()
        self.assertEqual(attached, [])
        self.assertEqual(ds.source_bins, {})
        self.assertNotIn(0, ds.camera_by_index)

    def test_watchdog_recovers_orphaned_camera_without_touching_active_or_offline(self):
        """Watchdog 5s phải phát hiện camera có trong camera_by_index nhưng vắng mặt khỏi source_bins & readd_timers."""
        ds = DeepStreamPipeline(max_batch_size=4)
        ds.pipeline = _FakePipeline()
        ds.streammux = _FakeElement("Stream-muxer")

        # slot 0: đang active hợp lệ (còn activity mới) -> không đụng
        ds.camera_by_index[0] = self._make_cam(0, "cam-active")
        ds.source_bins[0] = _FakeElement("source-bin-0")
        ds.source_status[0] = "active"
        ds._mark_source_activity(0)

        # slot 1: camera mồ côi (không có source_bin, không có readd_timer) -> phải lên lịch recovery
        ds.camera_by_index[1] = self._make_cam(1, "cam-orphan")

        # slot 2: đang chờ readd rồi -> không đặt trùng
        ds.camera_by_index[2] = self._make_cam(2, "cam-waiting")
        ds.source_readd_timers[2] = 999
        ds.source_status[2] = "waiting_readd"

        # slot 3: đã đánh dấu offline -> không tự bật lại
        ds.camera_by_index[3] = self._make_cam(3, "cam-offline")
        ds.source_status[3] = "offline"

        scheduled: list[int] = []
        orig_sched = ds._schedule_source_readd

        def _track_sched(sid: int) -> None:
            scheduled.append(sid)
            orig_sched(sid)

        ds._schedule_source_readd = _track_sched

        self.assertTrue(ds._watch_source_activity())
        self.assertEqual(scheduled, [1])
        self.assertEqual(ds.source_status[1], "waiting_readd")
        self.assertIn(1, ds.source_readd_timers)
        self.assertEqual(ds.source_status[0], "active")
        self.assertEqual(ds.source_status[3], "offline")

    def test_bus_call_fatal_core_error_quits_loop_and_ignores_late_removed_source_errors(self):
        """Lỗi fatal từ nvinfer/core -> fatal_error=True & loop.quit(); lỗi trễ từ slot đã gỡ bị bỏ qua."""
        ds = DeepStreamPipeline(max_batch_size=4)
        ds.pipeline = _FakePipeline()
        ds.streammux = _FakeElement("Stream-muxer")

        cam0 = self._make_cam(0, "san-cot-co")
        ds.camera_by_index[0] = cam0
        src0_bin = _FakeElement("source-bin-0", parent=ds.pipeline)
        ds.source_bins[0] = src0_bin
        ds.source_status[0] = "active"

        handled_sources: list[int] = []
        ds._handle_source_error = lambda sid, _e, _d: handled_sources.append(sid)

        loop = glib_harness.make_main_loop()()

        # 1) Lỗi trễ từ source-bin-9 và stream-enc-9 (đã gỡ khỏi camera_by_index) -> bỏ qua sạch
        late_src = _FakeElement("nvv4l2dec9", parent=_FakeElement("source-bin-9", parent=ds.pipeline))
        late_stm = _FakeElement("stream-enc-9", parent=ds.pipeline)
        ds.bus_call(None, _FakeErrorMessage(late_src, "late source error"), loop)
        ds.bus_call(None, _FakeErrorMessage(late_stm, "late stream error"), loop)
        self.assertEqual(handled_sources, [])
        self.assertFalse(ds.fatal_error)
        self.assertFalse(glib_harness.main_loop_quit_called)

        # 2) Lỗi từ active source-bin-0 -> xử lý ở tầng source, không kill pipeline
        active_dec = _FakeElement("nvv4l2dec0", parent=src0_bin)
        ds.bus_call(None, _FakeErrorMessage(active_dec, "rtsp disconnect"), loop)
        self.assertEqual(handled_sources, [0])
        self.assertFalse(ds.fatal_error)
        self.assertFalse(glib_harness.main_loop_quit_called)

        # 3) Lỗi từ phần tử lõi primary-inference (origin=None) -> thoát loop để Docker restart sạch
        pgie_elem = _FakeElement("primary-inference", parent=ds.pipeline)
        ds.bus_call(None, _FakeErrorMessage(pgie_elem, "Internal data stream error (-5)"), loop)
        self.assertTrue(ds.fatal_error)
        self.assertTrue(glib_harness.main_loop_quit_called)


if __name__ == "__main__":
    unittest.main(verbosity=2)
