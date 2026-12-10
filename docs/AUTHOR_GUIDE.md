# Sổ tay Kỹ thuật Crowd Detection — DeepStream 8.0 (Dành cho Tác giả)

Tài liệu tổng hợp toàn bộ kiến trúc Docker/DeepStream, luồng code `main_app/`, thuật toán thuần Python, thông số vận hành hiện hành, cách đọc log `Pipeline perf`, đóng gói Nuitka/systemd và bảng xử lý sự cố. Xem hướng dẫn chạy nhanh ở [README.md](../README.md) và hợp đồng Smart VMS tại [AI_MODULES_MQTT.md](../AI_MODULES_MQTT.md).

## Mục lục

1. [Docker & Quy tắc áp dụng thay đổi](#1-docker--quy-tắc-áp-dụng-thay-đổi)
2. [Kiến trúc DeepStream, Độ trễ thấp & Luồng 1 frame](#2-kiến-trúc-deepstream-độ-trễ-thấp--luồng-1-frame)
3. [Lộ trình đọc code & Bảng tra cứu sửa file](#3-lộ-trình-đọc-code--bảng-tra-cứu-sửa-file)
4. [Thuật toán thuần Python (`main_app/core/`)](#4-thuật-toán-thuần-python-main_appcore)
5. [Cấu hình hiện hành & Bảng tinh chỉnh](#5-cấu-hình-hiện-hành--bảng-tinh-chỉnh)
6. [Đọc log `Pipeline perf` & Chẩn đoán tụt FPS](#6-đọc-log-pipeline-perf--chẩn-đoán-tụt-fps)
7. [Mở rộng, Đóng gói & Testing](#7-mở-rộng-đóng-gói--testing)
8. [Troubleshooting & Lưu ý kỹ thuật cốt lõi](#8-troubleshooting--lưu-ý-kỹ-thuật-cốt-lõi)

---

## 1. Docker & Quy tắc áp dụng thay đổi

Hệ thống gồm **3 lớp**: (1) **Docker môi trường** kế thừa `huyquang/deepstream-app:8.0` (DeepStream 8.0, CUDA 12.8, TensorRT, `pyds`, OpenCV, PyQt5), (2) **Pipeline C++/GPU DeepStream** xử lý decode → infer → track hoàn toàn trong VRAM (`NVMM`), và (3) **Tầng Python [main_app/](../main_app/)** nhận metadata nhẹ để gom cụm, xác thực thời gian và gửi cảnh báo.

| Khái niệm / Cấu hình | Vai trò thực tế |
|---|---|
| [Dockerfile](../Dockerfile) | Cài thêm `boto3`, `botocore`, `python-dotenv`, `paho-mqtt`, `PyYAML`; bật `PYTHONUNBUFFERED=1` và đặt `AWS_REQUEST_CHECKSUM_CALCULATION=when_required`, `AWS_RESPONSE_CHECKSUM_VALIDATION=when_required` cho MinIO S3. |
| [docker-compose.yml](../docker-compose.yml) | Image `quanphan/deepstream-crowd:8.0`, container `crowd-ds-g1`, `network_mode: host` (gọi thẳng RTSP/MQTT/MinIO LAN), mount `./:/project`, gán GPU `device_ids: ["0"]`, `restart: unless-stopped`. Hỗ trợ biến `CAMERA_GROUP`, `CAMERA_CODES` để chia tải container. |
| **Element, Pad & `NVMM`** | Mỗi khối pipeline là Element (`sink` nhận → `src` đẩy). Buffer `memory:NVMM` nằm trên VRAM GPU, không copy qua RAM CPU. |
| **Pad Probe & Smart Copy** | Hàm `tiler_sink_pad_buffer_probe` đọc `NvDsBatchMeta` ở cuối pipeline GPU; chỉ copy ảnh RGBA (`CUDA_UNIFIED`) khi `needs_frame=True` hoặc số người `>= min_persons` hoặc đang bật debug. |

| Sau khi bạn sửa gì? | Lệnh áp dụng đúng |
|---|---|
| `.py`, `.yaml`, `pgie_config_yolo26.txt`, `config_tracker_*.yml` | `docker compose restart crowd-ds-g1` (giữ nguyên mount `./:/project`) |
| `.env` hoặc `docker-compose.yml` | `docker compose up -d` (cần recreate container mới đọc lại `env_file`) |
| [Dockerfile](../Dockerfile) hoặc [requirements.txt](../requirements.txt) | `docker compose build && docker compose up -d` |

---

## 2. Kiến trúc DeepStream, Độ trễ thấp & Luồng 1 frame

```mermaid
sequenceDiagram
    participant VMS as Smart VMS Broker
    participant MQTT as VmsMqttService
    participant MC as MainController
    participant DS as DeepStream GPU
    participant SLOT as LatestFrameSlot
    participant W as ThreadCrowdWorker
    participant EV as ThreadCrowdEvent + MinIO S3

    VMS->>MQTT: Retained cameras (smart_vms/cameras/zone/ZONE_ID)
    MQTT->>MC: CameraManager._reconcile() -> start/stop
    MC->>DS: request_add/remove_camera() qua GLib.idle_add()

    loop Moi frame tu RTSP
        DS->>DS: nvurisrcbin -> nvstreammux -> queue-pgie -> nvinfer -> nvtracker -> queue-main -> RGBA
        DS->>SLOT: Probe trich detections + Smart Copy + DS metrics
        W->>SLOT: get(max_age_s=0.35) luon lay frame tuoi nhat
        W->>W: Filter conf/ROI -> ProximityEvaluator -> CrowdPersistence
        W->>VMS: publish_bbox() QoS 0 (<= 10Hz)
        opt Khi cum duy tri >= persistence_seconds
            W->>W: annotate_crowd_frame + encode JPEG Q90
            W->>EV: sig_crowd.emit(CrowdEvent)
            EV->>EV: PutObject len MinIO S3
            EV->>VMS: Publish event QoS 1 (smart_vms/ai_events/CROWD_DETECTION)
            EV-->>W: complete_publish(track_ids, ok)
        end
    end
```

### Cơ chế cốt lõi (chống trễ, tự phục hồi & tối ưu RTX A400 4GB)

- **Chống trễ BBox 3 lớp:** `ds_controller.py` bắt signal `deep-element-added` ép `rtsp_latency_ms: 50`, `drop_on_latency: true` và `rtsp_tcp: true` (`protocols=4`) trực tiếp xuống `rtspsrc`/`rtpjitterbuffer` (tránh buffer mặc định 2000ms gây burst FPS); đặt `queue-pgie` và `queue-main` dạng `max-size-buffers=1, leaky=2` + `nvstreammux` (`attach-sys-ts=true`, `sync-inputs=false`); dùng `LatestFrameSlot` ghi đè `_latest` và hủy frame quá tuổi `max_frame_age_seconds: 0.35`.
- **Tự phục hồi RTSP 3 lớp:** (1) `nvurisrcbin` tự reconnect (`interval=5`, `attempts=5`), (2) `bus_call` tách lỗi theo đúng `source-bin-<slot>` để gỡ và `_readd_source` sau `readd_delay=5` mà không ảnh hưởng camera khác, (3) `_watch_source_activity` (5s) tái chế source bị im bặt.
- **Tối ưu RTX A400 4GB VRAM:** cố định `batch_size=4` (`nvstreammux` và `nvinfer` luôn khớp qua `MAX_BATCH_SIZE`) để hot-add/remove 1–4 camera không rebuild `.engine`; chuẩn hóa `1280×720` (`buffer_pool_size=4`, `num_extra_surfaces=1`); ép TensorRT `FP16` (`network-mode=2`, `workspace-size=512`); Smart Zero-Copy Probe; tracker NvDCF `featureImgSizeLevel=1` (`100` targets/cam) kèm preset `IOU` (`120` targets/cam); throttle MQTT BBox tối đa `10 Hz` (Web VMS timeout `0.35s`, gửi tức thì khi đổi trạng thái).
- **Khác biệt chính so với bản `src/` cũ (`FFmpeg + PyTorch + ByteTrack`) & Template YOLO11:** chuyển decode/infer/track hoàn toàn lên GPU (bỏ subprocess `ffmpeg` và `_MODEL_INFERENCE_LOCK` + `BYTETracker` CPU), hỗ trợ cả `CAMERA_SOURCE=mqtt` lẫn `file`, tách thuật toán thuần sang `main_app/core/` để unit test không cần GPU.

---

## 3. Lộ trình đọc code & Bảng tra cứu sửa file

### Lộ trình đọc code 7 bước

| Bước | File mở theo thứ tự | Vai trò & Điểm cần chú ý |
|---|---|---|
| **1. Cấu hình** | [Dockerfile](../Dockerfile), [docker-compose.yml](../docker-compose.yml), [.env.example](../.env.example), [main.yaml](../resources/configs/main.yaml), [param_config.yaml](../resources/param_config.yaml), [pgie_config_yolo26.txt](../resources/ds/pgie_config_yolo26.txt) | `MainConfig` nạp `main.yaml` rồi `.env` ghi đè; `load_param_config()` nạp `param_config.yaml`, cho phép `MAX_BATCH_SIZE` ghi đè `streammux.batch_size` rồi validate ngay khi import. |
| **2. Nhạc trưởng** | [main.py](../main.py), [main_controller.py](../main_app/controller/main_controller.py) | Cấp slot `0..batch_size-1`, bật `ThreadCrowdEvent` & `VmsMqttService` (hoặc file), chạy `ds_controller.run()`. **`GLib.MainLoop()` block MainThread** nên worker/MQTT chạy ở thread nền. |
| **3. Quản lý cam** | [vms_mqtt.py](../main_app/services/vms_mqtt.py), [camera_source.py](../main_app/services/camera_source.py) | Subscribe `smart_vms/cameras/zone/{ZONE_ID}` (retained, không gửi `getdevice`), đẩy `_reconcile` sang thread riêng có `_reconcile_lock`, ưu tiên `restream_urls["CROWD_DETECTION"]`. |
| **4. GPU Pipeline** | [ds_controller.py](../main_app/controller/ds_controller.py), [ds.py](../main_app/helpers/ds.py), [frame_slot.py](../main_app/helpers/frame_slot.py), [ds_metrics.py](../main_app/helpers/ds_metrics.py) | Mọi hot-add/remove từ thread khác bắt buộc đi qua `GLib.idle_add()` + `threading.Event`. Probe đọc box, Smart Copy RGBA và đẩy vào `LatestFrameSlot`. |
| **5. Worker cam** | [camera_controller.py](../main_app/controller/camera_controller.py), [thread_crowd_worker.py](../main_app/threads/thread_crowd_worker.py) | Mỗi camera 1 `QThread`: lấy frame tươi nhất → lọc class/conf/ROI → phân cụm + `CrowdPersistence` → cập nhật `camera.needs_frame` → gửi BBox & `sig_crowd.emit` (`Qt.DirectConnection`). |
| **6. Thuật toán** | [proximity.py](../main_app/core/proximity.py), [crowd_persistence.py](../main_app/core/crowd_persistence.py), [crowd_formatter.py](../main_app/core/crowd_formatter.py) | 100% thuần Python/NumPy/OpenCV, không dính GPU/DeepStream. |
| **7. Event & Tools** | [thread_crowd_event.py](../main_app/threads/thread_crowd_event.py), [s3_storage.py](../main_app/services/s3_storage.py), [crowd_event.py](../main_app/models/crowd_event.py), [event_log.py](../main_app/helpers/event_log.py), [tools/](../tools/), [tests/](../tests/) | 1 `ThreadCrowdEvent` chung dùng `ThreadPoolExecutor(max_workers=4)` upload S3 → publish MQTT QoS 1 → gọi `on_complete(track_ids, ok)` về `ThreadCrowdWorker`. |

### Bảng tra cứu "Muốn sửa gì → Mở file nào"

| Muốn chỉnh gì | File cần mở | Sau sửa cần làm gì |
|---|---|---|
| Biến kết nối VMS/S3, `CAMERA_SOURCE`, `CAMERA_CODES` | `.env` (mẫu [.env.example](../.env.example)) | `docker compose up -d` |
| Camera test offline (`CAMERA_SOURCE=file`) | `resources/configs/cameras.yaml` ([mẫu](../resources/configs/cameras.example.yaml)) | `docker compose restart crowd-ds-g1` |
| Ngưỡng thuật toán, RTSP latency, độ mượt BBox, debug | [resources/param_config.yaml](../resources/param_config.yaml) | `docker compose restart crowd-ds-g1` |
| File `.onnx`, `interval` skip frame, `cluster-mode` | [resources/ds/pgie_config_yolo26.txt](../resources/ds/pgie_config_yolo26.txt) | Xóa `.engine` nếu đổi model + `restart` |
| Tracker NvDCF / IOU | [config_tracker_NvDCF_perf.yml](../resources/ds/config_tracker_NvDCF_perf.yml) / [IOU](../resources/ds/config_tracker_IOU.yml) | `docker compose restart crowd-ds-g1` |
| Thuật toán gom cụm, persistence, chống đè/màu bbox | [main_app/core/](../main_app/core/__init__.py) | Chạy unit test + `restart` |

---

## 4. Thuật toán thuần Python (`main_app/core/`)

### 4.1. Phân cụm Phối cảnh 2.5D (`ProximityEvaluator`)

Cài đặt tại [proximity.py](../main_app/core/proximity.py):
- **Điểm chân (foot-point):** $f_i = \left(\frac{x_1 + x_2}{2},\ y_2\right)$.
- **Chiều dài đặc trưng:** $L_i = \max(w_i, h_i)$ (`length_mode: max`, hợp người ngồi/cúi) hoặc $L_i = h_i$ (`height`).
- **Khoảng cách bù nén trục Y:** $D(i, j) = \sqrt{(f_{x,i} - f_{x,j})^2 + \big((f_{y,i} - f_{y,j}) \times \text{y\_scale}\big)^2}$.
- **Nối cạnh & DFS:** hai người lân cận khi $D(i, j) \le \alpha \times \frac{L_i + L_j}{2}$. Tìm thành phần liên thông; cụm có $\ge \text{min\_persons}$ được đưa vào `CrowdPersistence`.

### 4.2. Xác thực thời gian & chống trùng (`CrowdPersistence`)

Thứ tự thực thi 6 bước trong `CrowdPersistence.update()` ([crowd_persistence.py](../main_app/core/crowd_persistence.py)):

0. **Dọn dẹp hết hạn:** loại candidate quá `effective_event_grace_s = max(track_grace_seconds, effective_hold_s, frame_interval_s * 2.5)`, dọn `_recent_notifications` quá `event_repeat_interval_seconds` và `_pending_notifications` quá `max(retry_delay_s * 6, 60s)`.
1. **Gộp cụm active chồng lấn:** các cụm $\ge \text{min\_persons}$ có `IoU >= overlap_merge_iou` (`0.45`) hoặc containment $\frac{\text{inter}}{\min(\text{area}_a, \text{area}_b)} \ge \text{overlap\_merge\_containment}$ (`0.60`) được gộp thành 1 cụm duy nhất và loại trùng `member_indices` để giữ đúng `person_count`.
2. **Global greedy matching 3 tầng:** tính điểm toàn cục mọi cặp `(cụm active, candidate)` theo `overlap * 10 + hist_overlap * 3 + iou * 5 + max(0, 1 - center_ratio)` (ưu tiên cụm lớn hơn và candidate xuất hiện trước), tránh cụm nhỏ tách ra cướp nhầm trạng thái của đám đông lớn. Lịch sử `history_track_ids` giữ tối đa `128` ID gần nhất (FIFO) thay vì xóa trắng. Cập nhật riêng đồng hồ hiển thị `display_started_at` độc lập với `started_at`.
3. **Hấp thụ active–holding & Hold an toàn:**
   - Candidate chưa match bị hấp thụ vào candidate active nếu trùng `>= max(2, len // 2)` real ID, hoặc `IoU >= min(0.35, overlap_merge_iou)`, hoặc `containment >= 0.60`, hoặc `smoothed_bbox` overlap mạnh. Khi hấp thụ, **kế thừa toàn bộ** `min(started_at)`, `min(display_started_at)`, `notified`, `publishing`, `max(last_publish_attempt)`, `max(last_successful_publish)` và lịch sử ID.
   - Nếu vẫn đang **hold** (`<= effective_hold_s`): chỉ bám theo cụm con có `len >= min(min_persons, max(3, min_persons - 1))` (`4` với ngưỡng `5`) **và** trùng ít nhất `min(2, len(cand_real))` real `track_id`; ngược lại **đóng băng bbox cũ** tại chỗ hết `hold_seconds` để không nhảy qua lại giữa các cặp 2 người đang đi bộ.
4. **Gộp holding–holding chồng lấn:** gộp các candidate holding chồng nhau trên ngưỡng `overlap_merge_*`.
5. **Đánh giá bắn sự kiện (`ready`):** chỉ kiểm tra **sau** bước 1–4 khi đủ `persistence_seconds`, không đang `publishing`, qua cooldown `retry_delay_s`/`repeat_interval_s` và **không bị chặn** bởi `_recent_notifications` / `_pending_notifications` (khớp theo `crowd_id`, `>= max(2, ceil(min_len * 0.5))` real ID, `IoU >= spatial_iou_threshold` hoặc `containment >= min(0.50, overlap_merge_containment)`).
6. **Xuất `display_crowds`:** ẩn cụm chưa đạt `min_display_seconds` (trừ khi đã đủ `duration_s` / đang `publishing` / đã `notified`), làm mượt EMA (`smoothing_alpha`), và chạy `_merge_overlapping_display_crowds` để xử lý trễ EMA trên `smoothed_bbox` mà không khóa dính candidate active.

### 4.3. Định dạng hiển thị & Snapshot (`crowd_formatter.py`)

Cả **BBox realtime Web VMS** (`build_bbox_detections`, tọa độ chuẩn hóa `0..1`) lẫn **ảnh snapshot JPEG** (`annotate_crowd_frame`) tại [crowd_formatter.py](../main_app/core/crowd_formatter.py) đều **đồng nhất màu đỏ** (`#ff0000` / `(0, 0, 255)`) và chỉ hiển thị số người (`<N> người` / `<N> nguoi`, không đánh `#1`, `#2`). Riêng ảnh snapshot thêm viền đen mỏng khi có `>= 2` cụm và pill nhãn nền đỏ chữ trắng có `_place_label_rect` dịch dọc tránh đè chữ. Các cá nhân nằm trong `display_crowds.member_indices` được ẩn bbox xanh đơn lẻ (`#00ff00`).

---

## 5. Cấu hình hiện hành & Bảng tinh chỉnh

Thông số kết nối/secret nằm trong `.env` (ghi đè [main.yaml](../resources/configs/main.yaml)); toàn bộ ngưỡng thuật toán và pipeline nằm trong [param_config.yaml](../resources/param_config.yaml) và [pgie_config_yolo26.txt](../resources/ds/pgie_config_yolo26.txt):

| Nhóm | Tham số chính & Giá trị hiện tại | Ý nghĩa nhanh |
|---|---|---|
| `model` / PGIE | `class_ids: [0]`, `min_confidence: 0.7`, `pre-cluster-threshold: 0.5`, `nms-iou-threshold: 0.55`, `interval: 0`, `cluster-mode: 2` | PGIE giữ threshold `0.5` cho `nvtracker` bám tốt; Python lọc lại `>= 0.7`. Đổi `interval=1` để giảm ~45% tải GPU. |
| `streammux` | `width: 1280`, `height: 720`, `batch_size: 4`, `buffer_pool_size: 4`, `batched_push_timeout: 33000`, `sync_inputs: false`, `attach_sys_ts: true` | Khớp `imgsz=1280`, tiết kiệm VRAM 2.25× so với 1080p; `MAX_BATCH_SIZE` trong `.env` ghi đè `batch_size`. |
| `tracker` | `640×384`, `ll_config_file: resources/ds/config_tracker_NvDCF_perf.yml` | NvDCF `100` targets/cam; đổi sang `config_tracker_IOU.yml` nếu cần nhẹ VRAM hơn. |
| `reconnect` | `interval: 5`, `attempts: 5`, `drop_on_latency: true`, `rtsp_latency_ms: 50`, `low_latency_mode: false`, `readd_delay: 5`, `rtsp_tcp: true`, `num_extra_surfaces: 1` | Ép RTP/TCP + buffer thấp để không dồn frame cũ. |
| `proximity` | `alpha: 2.0`, `y_scale: 1.2`, `length_mode: max` | Khoảng cách đứng gần có bù nén chiều sâu trục Y. |
| `crowd` | `min_persons: 5`, `persistence_seconds: 300.0`, `track_grace_seconds: 3.5`, `spatial_iou_threshold: 0.25`, `center_distance_ratio: 0.8`, `event_repeat_interval_seconds: 900.0`, `event_retry_delay_seconds: 5.0`, `bbox_padding_percent: 10.0`, `severity_medium/high: 5/10`, `overlap_merge_iou: 0.45`, `overlap_merge_containment: 0.60` | Cảnh báo sau 5 phút, lặp sau 15 phút, gộp 2 cụm overlap/chứa nhau >= 45% IoU hoặc >= 60% containment. |
| `bbox` | `publish_all_person: true`, `hold_seconds: 1.0`, `min_display_seconds: 1.5`, `smoothing_alpha: 0.25`, `publish_max_fps: 10.0`, `max_frame_age_seconds: 0.35` | Chống lóe khung thoáng qua (`1.5s`), đóng băng hold `1.0s`, mượt cạnh EMA `0.25`, hủy frame quá `0.35s`. |
| `debug` | `video_enabled: false`, `frame_save_enabled: false`, `performance_log_interval_seconds: 5.0`, `cluster_log_interval_seconds: 1.0`, `ds_metrics_enabled: true` | Luôn tắt `video_enabled` trên Production để khỏi ngốn CPU/VRAM. |

**4 cặp tham số bắt buộc phải khớp nhau:**
1. `pgie_config_yolo26.txt` (`batch-size`) ↔ `streammux.batch_size` (`MAX_BATCH_SIZE`) ↔ hậu tố `_b<batch>_` trong `model-engine-file`.
2. `pgie_config_yolo26.txt` (`num-detected-classes=1`) ↔ [labels.txt](../resources/ds/labels.txt) (`person`) ↔ `model.class_ids: [0]`.
3. `streammux` (`1280×720`) ↔ tọa độ pixel `roi` trong `cameras.yaml` (nếu cấu hình `CAMERA_SOURCE=file`).
4. `container_name: crowd-ds-g1` ↔ tên service `crowd-ds-g1` trong `docker-compose.yml` (cho `check_service.py`).

### Bảng tinh chỉnh nhanh theo tình huống

| Triệu chứng | Tham số cần chỉnh |
|---|---|
| Camera góc cao gần thẳng đứng, người đứng thưa đã gom cụm | Giảm `proximity.y_scale` (`1.2 → 1.0`), giảm `proximity.alpha` (`2.0 → 1.3–1.6`) |
| Camera góc thấp nhìn xiên sâu, người xếp hàng dọc khó gom | Tăng `proximity.y_scale` (`1.2 → 1.6–2.0`) |
| 1 người bị tách thành 2 bbox gây đếm dư | Hạ `nms-iou-threshold` trong `pgie_config_yolo26.txt` (`0.55 → 0.45`) |
| Sót người đứng xa / tối màu | Giảm `model.min_confidence` (`0.7 → 0.55–0.6`) |
| Đoàn người đi qua hay chớp khung đỏ | Tăng `bbox.min_display_seconds` (`1.5 → 2.0–2.5`); giữ `bbox.hold_seconds` thấp (`0.8–1.0`) |
| Hai đám đông gần nhau vẫn còn 2 bbox đè nhau nhẹ | Giảm `crowd.overlap_merge_containment` (`0.60 → 0.50`) hoặc `overlap_merge_iou` (`0.45 → 0.35`) |
| Vượt tải VRAM / FPS thấp trên RTX A400 4GB | Đặt `interval=1` (`pgie_config_yolo26.txt`) → đổi sang `config_tracker_IOU.yml` → tách cam qua `CAMERA_CODES` |

---

## 6. Đọc log `Pipeline perf` & Chẩn đoán tụt FPS

Mỗi `5s`, `ThreadCrowdWorker` ghi log `avg/max ms` tổng hợp cả tầng DeepStream và Python vào `logs/app.log`:

```text
Pipeline perf camera=san-cot-co frames=74 fps=14.80 src_fps=14.80 dec_fps=14.80 ds_drop=0/0 slot_drop=0/0 age=9.6/26.6ms bbox_ok=37/37 ds=[read_gap=67.5/92.0ms decode=2.4/5.1ms mux=18.2/34.0ms q_pgie=0.3/1.1ms infer=6.8/11.2ms track=2.1/4.3ms conv=0.6/1.2ms copy=0.0/1.8ms ds_total=30.4/45.0ms] py=[cluster=0.2/0.4ms crowd=0.0/0.1ms bbox_build=0.1/0.1ms bbox_publish=0.1/0.2ms annotate=0.0/0.0ms snapshot_encode=0.0/0.0ms loop=0.4/1.0ms]
```

| Nhóm chỉ số | Ý nghĩa & Mức bình thường (RTX A400) |
|---|---|
| `frames` / `fps` | Số frame Python xử lý xong trong 5s và FPS thực tế; khỏe mạnh khi khớp `src_fps`. |
| `src_fps` / `dec_fps` | Tần suất frame vào/ra bộ decode NVDEC; nếu `dec_fps < src_fps` là rớt gói hoặc nghẽn decode. *(Lưu ý: `nvv4l2decoder` trên một số luồng trả `src_fps=0.00` nếu pad timing không gắn PTS, kiểm tra thực tế bằng `ffprobe`.)* |
| `ds_drop=P/M` | `P`: rớt tại `queue-pgie` (`nvinfer` chậm hơn cam); `M`: rớt tại `queue-main`. Chuẩn là `0/0`. |
| `slot_drop=A/B` | `A`: frame bị ghi đè trong `LatestFrameSlot`; `B`: frame bị hủy vì quá `max_frame_age_seconds`. Chuẩn là `0/0`. |
| `age` / `bbox_ok` | Độ trễ từ probe tới worker (`avg < 20ms`, `max < 150ms`); tỷ lệ gửi MQTT BBox thành công (`X == Y`). |
| `ds=[...]` | `read_gap` (`~67ms` @15fps / `~100ms` @10fps), `decode` (`1–6ms`), `mux` (`0–40ms`), `q_pgie` (`< 2ms`), `infer` (`5–35ms` tùy số cam), `track` (`1–8ms`), `conv` (`1–10ms`), `copy` (`0ms` khi ít người, `~6ms` khi có khung RGBA), `ds_total` (`< 90ms`). |
| `py=[...]` | `cluster`, `crowd`, `bbox_build`, `bbox_publish`, `annotate`, `snapshot_encode`, `loop` (`loop_avg < 2–6ms`). |

| Dấu hiệu tụt FPS | Nguyên nhân & Cách kiểm tra/xử lý |
|---|---|
| `src_fps`/`dec_fps ≈ 10.0`, `ds_drop=0/0` | Camera RTSP thực chất chỉ phát 10 FPS (Smart Codec/VFR). Kiểm chứng: `ffprobe -v error -rtsp_transport tcp -select_streams v:0 -show_entries stream=r_frame_rate,avg_frame_rate -of default=nw=1 "<rtsp_url>"`. |
| `dec_fps < src_fps` hoặc `ds.decode > 25ms` | Nghẽn mạng LAN/MediaMTX hoặc quá nhiều luồng decode 1080p/H.265 nặng. |
| `ds.infer` cao + `ds_drop P > 0` | `nvinfer` quá tải batch → bật `interval=1` trong `pgie_config_yolo26.txt` hoặc chia cam sang container khác. |
| `ds.track > 15ms` | Cảnh quá đông người làm NvDCF nặng → đổi sang [config_tracker_IOU.yml](../resources/ds/config_tracker_IOU.yml). |
| `slot_drop A > 0` + `py.loop` cao | Python xử lý chậm (tắt `debug.video_enabled`, kiểm tra độ trễ MQTT Broker). |

---

## 7. Mở rộng, Đóng gói & Testing

- **Polygon ROI:** với `CAMERA_SOURCE=file`, đặt `roi: [[x, y], ...]` theo tọa độ `1280×720` trong `cameras.yaml` (`foot_point_in_polygon` tự lọc theo điểm chân). Với MQTT, có thể mở rộng subscribe `smart_vms/cameras/+/ai_zones/CROWD_DETECTION` (xem [AI_MODULES_MQTT.md](../AI_MODULES_MQTT.md)) rồi quy đổi từ `0..1` sang `1280×720`.
- **Model multi-class:** dùng [tools/class_filter.py](../tools/class_filter.py) sinh `filter-out-class-ids`, cập nhật `num-detected-classes`, `labels.txt` và `model.class_ids`.
- **Chia tải Multi-container / Multi-GPU:** bật `crowd-ds-g2` trong [docker-compose.yml](../docker-compose.yml), chia cam qua `CAMERA_CODES`, và **bắt buộc đặt `MQTT_CLIENT_ID` khác nhau** cho mỗi container.
- **Stream debug RTMP:** đặt `IS_STREAM=true` và `STREAM_URL=rtmp://<media-server>:1935/live` trong `.env` (tốn thêm VRAM do bật `nvdsosd` + `nvv4l2h264enc`).
- **Build binary Nuitka (tùy chọn bảo mật source):** vì `pyds.so` lỗi RPATH với `--standalone`, script [build.sh](../build.sh) build trong container với `--nofollow-imports --include-package=main_app` để sinh `build/main.bin` + `build/docker-compose.binary.yml`:
  ```bash
  ./build.sh
  docker exec crowd-ds-g1 bash -lc 'cd build && timeout 15s ./main.bin'   # test nhanh
  cd build && docker compose -f docker-compose.binary.yml up -d         # chạy production
  ```
  *(Lưu ý: `.engine` gắn với GPU + phiên bản TensorRT, đổi máy cần để DeepStream build lại.)*
- **Unit & Integration Tests:**
  ```bash
  # Đầy đủ mọi suite bên trong container DeepStream:
  docker compose exec crowd-ds-g1 python3 -m unittest discover -s tests -v
  # Thuần Python/NumPy trên máy Windows dev (không cần GPU/pyds/cv2/PyYAML):
  python tests/test_crowd_persistence.py
  python tests/test_ds_metrics.py
  ```

<details>
<summary>Cài <code>tools/check_fps.py</code> chạy nền bằng systemd (<code>crowd-fps-tracer.service</code>)</summary>

Thay `<USER>` và `<PROJECT_DIR>` bằng đường dẫn tuyệt đối trên máy host (cần `docker` CLI và `python3-yaml`):

```bash
sudo tee /etc/systemd/system/crowd-fps-tracer.service > /dev/null << 'UNIT'
[Unit]
Description=Crowd DeepStream FPS tracer
After=docker.service network-online.target
Wants=network-online.target
Requires=docker.service

[Service]
Type=simple
User=<USER>
WorkingDirectory=<PROJECT_DIR>
ExecStart=/usr/bin/python3 tools/check_fps.py --interval 30
Restart=on-failure
RestartSec=10
StandardOutput=append:<PROJECT_DIR>/logs/check_fps.systemd.log
StandardError=append:<PROJECT_DIR>/logs/check_fps.systemd.log

[Install]
WantedBy=multi-user.target
UNIT

sudo systemctl daemon-reload
sudo systemctl enable --now crowd-fps-tracer.service
sudo systemctl status crowd-fps-tracer.service
```

Gỡ bỏ khi không dùng: `sudo systemctl disable --now crowd-fps-tracer.service && sudo rm /etc/systemd/system/crowd-fps-tracer.service && sudo systemctl daemon-reload`.

</details>

---

## 8. Troubleshooting & Lưu ý kỹ thuật cốt lõi

| Hiện tượng / Lỗi | Nguyên nhân | Cách xử lý |
|---|---|---|
| `cudaErrorMemoryAllocation` / container restart liên tục | Tràn VRAM RTX A400 4GB | Giữ `MAX_BATCH_SIZE=4` (hoặc `3`), đặt `interval=1` (`pgie_config_yolo26.txt`), đổi tracker sang `config_tracker_IOU.yml`, tắt `IS_STREAM=false` |
| Không detect được hoặc ra quá nhiều box trùng/rác | Sai `cluster-mode` YOLO26 | Xem `[HINT]` khi export: `end2end=False` → `cluster-mode=2`; `end2end=True` → `cluster-mode=4` |
| Thiếu `libnvdsinfer_custom_impl_Yolo.so` | Chưa build parser C++ | Chạy `docker compose run --rm --no-deps --entrypoint "" crowd-ds-g1 make -C resources/ds/nvdsinfer_custom_impl_Yolo CUDA_VER=12.8 clean all` |
| `Không còn slot trống (max_batch_size=4)` | Zone có nhiều hơn `batch_size` camera | Tách tải qua `CAMERA_CODES` sang `crowd-ds-g2` hoặc tăng `MAX_BATCH_SIZE` |
| Đứng lâu ở `Building the TensorRT Engine` | Build FP16 lần đầu (2–5 phút) | Chờ tạo xong `/project/model_b4_gpu0_fp16.engine` (nếu đổi model `.onnx` phải `rm -f model_b*_gpu*.engine` trước khi restart) |
| Web VMS không hiện BBox hoặc BBox trễ pha | Sai `MQTT_*`/`ORG_ID` hoặc buffer dồn | Kiểm tra `MQTT connected`, `bbox_ok`, `age=...ms`; giữ `rtsp_latency_ms: 50` và `max_frame_age_seconds: 0.35` |
| `MQTT disconnected` lặp liên tục mỗi ~2s | Hai container/máy dùng **trùng `MQTT_CLIENT_ID`** | Tìm và tắt container trùng hoặc đổi `MQTT_CLIENT_ID` riêng cho từng máy rồi `docker compose up -d` |
| S3 báo `403 SignatureDoesNotMatch` | Sai secret hoặc thiếu patch `botocore >= 1.36` | Kiểm tra `.env`; build lại image để có `AWS_*_CHECKSUM_*=when_required` |
| S3 báo `RequestTimeTooSkewed` | Lệch đồng hồ host > 15 phút | Bật NTP trên host (`timedatectl set-ntp true`) |
| Export lỗi `KeyError: 'feats'` hoặc thiếu `onnxscript` | PyTorch/Ultralytics gọi nhầm đường export | Đã fix trong [tools/export_yolo26.py](../tools/export_yolo26.py) (khóa `end2end` trước `fuse()`, ép `dynamo=False`); xóa `build/yolo26-export/.venv` rồi chạy lại |

### 7 lưu ý kỹ thuật dễ vấp của project
1. **`botocore >= 1.36` với MinIO S3:** phải giữ `request_checksum_calculation="when_required"` và `response_checksum_validation="when_required"` ở cả [s3_storage.py](../main_app/services/s3_storage.py) lẫn `ENV` trong [Dockerfile](../Dockerfile).
2. **Không gửi `smart_vms/cameras/getdevice` khi khởi động:** Broker đã giữ retained danh sách camera ở `smart_vms/cameras/zone/{ZONE_ID}`; tự bắn `getdevice` có thể ghi đè rỗng danh sách zone.
3. **Đường dẫn cache engine:** `NvDsInferYoloCudaEngineGet` ghi file tại `/project/model_b4_gpu0_fp16.engine`, nên [pgie_config_yolo26.txt](../resources/ds/pgie_config_yolo26.txt) giữ `model-engine-file=../../model_b4_gpu0_fp16.engine` để không bị rebuild mỗi lần restart.
4. **Mật khẩu chứa dấu `#` trong `.env`:** giá trị như `MQTT_PASS=myPass@123#` phải viết liền sau `=`, không có dấu cách trước `#`, để cả `docker compose` lẫn `python-dotenv` đọc trọn vẹn.
5. **`.gitignore` và thư mục `main_app/core/`:** vì [.gitignore](../.gitignore) có dòng `core`, `git status` sẽ không hiển thị `main_app/core/*.py`, nhưng `rsync` vẫn đồng bộ đầy đủ lên server.
6. **Không dùng Kalman velocity hay thread heartbeat bắn lặp bbox cũ:** dễ kéo lùi/lệch bbox khi người đổi hướng; dùng `min_display_seconds` + hold cố định vị trí + EMA.
7. **Không train chung GPU RTX A400** với container đang chạy inference realtime và **không dùng `fflags nobuffer` / `max_delay 0`** nếu debug RTSP qua FFmpeg (làm mở stream chậm ~11s và tụt FPS).
