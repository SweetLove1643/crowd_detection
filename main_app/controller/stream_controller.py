import logging

import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst
import pyds

from ..helpers.utils import load_labels
from ..models import mainConfig

logger = logging.getLogger("stream_controller")
LABELS = load_labels()


class StreamOutputManager:
    """Nhánh tuỳ chọn: mỗi camera -> vẽ bbox (nvdsosd) -> H.264 -> RTMP.

    Bật bằng IS_STREAM=true + STREAM_URL. Mỗi camera đẩy lên STREAM_URL/<camera_code>.
    """

    BOX_COLOR = (0.0, 1.0, 0.0)

    def __init__(self, pipeline, demux, active_cameras):
        self.pipeline = pipeline
        self.demux = demux
        self.active_cameras = list(active_cameras)
        self.camera_by_index = {camera.index: camera for camera in self.active_cameras}
        self.stream_enabled = bool(getattr(mainConfig, "IS_STREAM", False))
        self._demux_src_pads = {}
        self._stream_branches = {}

    @property
    def requires_stream_branch(self) -> bool:
        return self.stream_enabled

    def register_camera(self, camera) -> None:
        self.camera_by_index[camera.index] = camera
        if camera not in self.active_cameras:
            self.active_cameras.append(camera)

    def unregister_camera(self, source_id: int) -> None:
        cam = self.camera_by_index.pop(source_id, None)
        if cam is not None and cam in self.active_cameras:
            self.active_cameras.remove(cam)

    def setup(self):
        if not self.stream_enabled:
            logger.info("Stream output disabled")
            return
        for camera in self.active_cameras:
            logger.info("Media server publish target: %s", self._build_stream_url(camera))

    def attach_camera_branches(self):
        if not self.requires_stream_branch:
            return
        for camera in self.active_cameras:
            self._link_demux_branch(camera.index)

    def shutdown(self):
        return

    def set_stream_enabled(self, source_id: int, enabled: bool) -> bool:
        branch = self._stream_branches.get(source_id)
        if branch is None:
            return False
        valve = branch.get("valve")
        if valve is None:
            return False
        valve.set_property("drop", not bool(enabled))
        camera = self.camera_by_index.get(source_id)
        if camera is not None:
            camera.stream_enabled = bool(enabled)
        label = camera.code if camera is not None else source_id
        logger.info("Source %s (%s): stream %s", source_id, label, "enabled" if enabled else "disabled")
        return True

    def _build_stream_url(self, camera) -> str:
        if camera is None:
            return ""
        base_url = (getattr(mainConfig, "STREAM_URL", "") or "").rstrip("/")
        if not base_url:
            return ""
        cam_slug = camera.code or camera.id
        return f"{base_url}/{cam_slug}"

    def _request_mux_video_pad(self, mux):
        sink_pad = mux.request_pad_simple("video")
        if sink_pad is not None:
            return sink_pad
        pad_template = mux.get_pad_template("video")
        if pad_template is None:
            return None
        return mux.request_pad(pad_template, None, None)

    def _set_border_color(self, rect_params, color):
        rect_params.border_color.red = color[0]
        rect_params.border_color.green = color[1]
        rect_params.border_color.blue = color[2]
        rect_params.border_color.alpha = 1.0

    def _set_text_style(self, text_params, bg_color, font_color):
        text_params.font_params.font_name = "Serif"
        text_params.font_params.font_size = 14
        text_params.font_params.font_color.red = font_color[0]
        text_params.font_params.font_color.green = font_color[1]
        text_params.font_params.font_color.blue = font_color[2]
        text_params.font_params.font_color.alpha = 1.0
        text_params.set_bg_clr = 1
        text_params.text_bg_clr.red = bg_color[0]
        text_params.text_bg_clr.green = bg_color[1]
        text_params.text_bg_clr.blue = bg_color[2]
        text_params.text_bg_clr.alpha = 0.8

    def _build_media_server_branch(self, source_id: int):
        tee = Gst.ElementFactory.make("tee", f"demux-tee-{source_id}")
        valve = Gst.ElementFactory.make("valve", f"stream-valve-{source_id}")
        queue_stream = Gst.ElementFactory.make("queue", f"stream-queue-{source_id}")
        conv_preosd = Gst.ElementFactory.make("nvvideoconvert", f"stream-conv-preosd-{source_id}")
        caps_preosd = Gst.ElementFactory.make("capsfilter", f"stream-rgba-caps-{source_id}")
        caps_preosd.set_property("caps", Gst.Caps.from_string("video/x-raw(memory:NVMM), format=RGBA"))
        nvosd = Gst.ElementFactory.make("nvdsosd", f"stream-osd-{source_id}")
        conv_postosd = Gst.ElementFactory.make("nvvideoconvert", f"stream-conv-postosd-{source_id}")
        capsfilter = Gst.ElementFactory.make("capsfilter", f"stream-caps-{source_id}")
        capsfilter.set_property("caps", Gst.Caps.from_string("video/x-raw(memory:NVMM), format=I420"))
        enc = Gst.ElementFactory.make("nvv4l2h264enc", f"stream-enc-{source_id}")
        parse = Gst.ElementFactory.make("h264parse", f"stream-parse-{source_id}")
        identity = Gst.ElementFactory.make("identity", f"stream-identity-{source_id}")
        queue_mux = Gst.ElementFactory.make("queue", f"stream-muxq-{source_id}")
        mux = Gst.ElementFactory.make("flvmux", f"stream-flvmux-{source_id}")
        sink = Gst.ElementFactory.make("rtmpsink", f"stream-sink-{source_id}")

        elements = [
            tee, valve, queue_stream, conv_preosd, caps_preosd, nvosd,
            conv_postosd, capsfilter, enc, parse, identity, queue_mux, mux, sink,
        ]
        if any(elem is None for elem in elements):
            logger.error("Unable to create media-server branch elements for source %s", source_id)
            return None

        queue_stream.set_property("max-size-buffers", 4)
        queue_stream.set_property("leaky", 2)

        if nvosd.find_property("process-mode"):
            nvosd.set_property("process-mode", 0)
        if nvosd.find_property("display-text"):
            nvosd.set_property("display-text", 1)
        if enc.find_property("bitrate"):
            enc.set_property("bitrate", 2000000)
        if enc.find_property("maxperf-enable"):
            enc.set_property("maxperf-enable", 1)
        if enc.find_property("insert-sps-pps"):
            enc.set_property("insert-sps-pps", 1)
        if enc.find_property("iframeinterval"):
            enc.set_property("iframeinterval", 15)
        if enc.find_property("idrinterval"):
            enc.set_property("idrinterval", 15)
        if enc.find_property("insert-aud"):
            enc.set_property("insert-aud", 1)
        if parse.find_property("config-interval"):
            parse.set_property("config-interval", 1)
        if identity.find_property("single-segment"):
            identity.set_property("single-segment", True)
        if identity.find_property("sync"):
            identity.set_property("sync", False)
        queue_mux.set_property("max-size-buffers", 0)
        queue_mux.set_property("max-size-time", 0)
        queue_mux.set_property("max-size-bytes", 0)
        queue_mux.set_property("leaky", 2)
        if mux.find_property("streamable"):
            mux.set_property("streamable", True)
        if mux.find_property("skip-backwards-streams"):
            mux.set_property("skip-backwards-streams", True)
        if sink.find_property("sync"):
            sink.set_property("sync", False)
        if sink.find_property("async"):
            sink.set_property("async", False)

        camera = self.camera_by_index.get(source_id)
        initial_drop = not bool(getattr(camera, "stream_enabled", True)) if camera is not None else False
        valve.set_property("drop", initial_drop)
        stream_url = self._build_stream_url(camera)
        if not stream_url:
            logger.warning("Missing stream URL info for source %s", source_id)
            return None
        sink.set_property("location", stream_url)

        for elem in elements:
            self.pipeline.add(elem)

        def _label_probe(pad, info, _):
            gst_buffer = info.get_buffer()
            if not gst_buffer:
                return Gst.PadProbeReturn.OK
            batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
            if not batch_meta or not batch_meta.frame_meta_list:
                return Gst.PadProbeReturn.OK

            l_frame = batch_meta.frame_meta_list
            while l_frame is not None:
                try:
                    frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
                except StopIteration:
                    break

                l_obj = frame_meta.obj_meta_list
                while l_obj is not None:
                    try:
                        obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
                    except StopIteration:
                        break

                    object_id = int(obj_meta.object_id)
                    class_id = int(obj_meta.class_id)
                    name = LABELS[class_id] if 0 <= class_id < len(LABELS) else str(class_id)
                    label = f"{name} #{object_id}"
                    obj_meta.text_params.display_text = label
                    obj_meta.obj_label = label
                    self._set_border_color(obj_meta.rect_params, self.BOX_COLOR)
                    self._set_text_style(obj_meta.text_params, self.BOX_COLOR, (0.0, 0.0, 0.0))

                    try:
                        l_obj = l_obj.next
                    except StopIteration:
                        break

                try:
                    l_frame = l_frame.next
                except StopIteration:
                    break
            return Gst.PadProbeReturn.OK

        tee_pad_stream = tee.request_pad(tee.get_pad_template("src_%u"), None, None)
        if tee_pad_stream is None:
            logger.error("Unable to request tee pad for source %s", source_id)
            return None
        if tee_pad_stream.link(valve.get_static_pad("sink")) != Gst.PadLinkReturn.OK:
            logger.error("Failed to link tee pad to valve for source %s", source_id)
            return None
        if not valve.link(queue_stream):
            logger.error("Failed to link valve to queue for source %s", source_id)
            return None

        queue_stream.get_static_pad("sink").add_probe(Gst.PadProbeType.BUFFER, _label_probe, None)

        queue_stream.link(conv_preosd)
        conv_preosd.link(caps_preosd)
        caps_preosd.link(nvosd)
        nvosd.link(conv_postosd)
        conv_postosd.link(capsfilter)
        capsfilter.link(enc)
        enc.link(parse)
        if not parse.link(identity):
            logger.error("Failed to link parse to identity for source %s", source_id)
            return None
        if not identity.link(queue_mux):
            logger.error("Failed to link identity to queue_mux for source %s", source_id)
            return None

        sink_pad = self._request_mux_video_pad(mux)
        if sink_pad is None:
            logger.error("Unable to request flvmux pad for source %s", source_id)
            return None
        if queue_mux.get_static_pad("src").link(sink_pad) != Gst.PadLinkReturn.OK:
            logger.error("Failed to link queue_mux to flvmux for source %s", source_id)
            return None
        if not mux.link(sink):
            logger.error("Failed to link flvmux to rtmpsink for source %s", source_id)
            return None

        self._stream_branches[source_id] = {
            "tee": tee,
            "valve": valve,
            "tee_pad_stream": tee_pad_stream,
            "mux_pad": sink_pad,
            "queue": queue_stream,
            "parse": parse,
            "identity": identity,
            "queue_mux": queue_mux,
            "mux": mux,
            "sink": sink,
            "managed_elements": elements,
        }

        return tee

    def _link_demux_branch(self, source_id: int):
        if not self.requires_stream_branch or self.demux is None:
            return
        tee = self._build_media_server_branch(source_id)
        if tee is None:
            return

        src_pad = self._demux_src_pads.get(source_id)
        if src_pad is None:
            src_pad = self.demux.request_pad_simple(f"src_{source_id}")
        if src_pad is None:
            logger.error("Unable to request demux pad for source %s", source_id)
            return
        self._demux_src_pads[source_id] = src_pad
        sink_pad = tee.get_static_pad("sink")
        if src_pad.link(sink_pad) != Gst.PadLinkReturn.OK:
            logger.error("Failed to link demux pad for source %s", source_id)
        else:
            self._stream_branches[source_id]["demux_src_pad"] = src_pad
            self._stream_branches[source_id]["tee_sink_pad"] = sink_pad
            for element in self._stream_branches[source_id].get("managed_elements", []):
                sync_result = element.sync_state_with_parent()
                if sync_result == Gst.StateChangeReturn.FAILURE:
                    logger.warning(
                        "Failed to sync %s with parent for source %s",
                        element.get_name(),
                        source_id,
                    )
            self.pipeline.sync_children_states()
            logger.info("Linked demux pad for source %s", source_id)

    def _remove_camera_branch(self, source_id: int):
        branch = self._stream_branches.get(source_id)
        if branch is None:
            return

        demux_src_pad = branch.get("demux_src_pad")
        tee_sink_pad = branch.get("tee_sink_pad")
        if demux_src_pad is not None and tee_sink_pad is not None:
            demux_src_pad.unlink(tee_sink_pad)

        tee = branch.get("tee")
        tee_pad_stream = branch.get("tee_pad_stream")
        if tee is not None and tee_pad_stream is not None:
            tee.release_request_pad(tee_pad_stream)

        mux = branch.get("mux")
        mux_pad = branch.get("mux_pad")
        queue_mux = branch.get("queue_mux")
        if queue_mux is not None and mux_pad is not None:
            queue_mux_src_pad = queue_mux.get_static_pad("src")
            if queue_mux_src_pad is not None:
                queue_mux_src_pad.unlink(mux_pad)
        if mux is not None and mux_pad is not None:
            mux.release_request_pad(mux_pad)

        sink = branch.get("sink")
        if sink is not None:
            sink.send_event(Gst.Event.new_eos())

        for element in reversed(branch.get("managed_elements", [])):
            element.set_state(Gst.State.NULL)

        for element in branch.get("managed_elements", []):
            try:
                self.pipeline.remove(element)
            except Exception:
                pass

        self._stream_branches.pop(source_id, None)
