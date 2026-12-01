# Crowd Detection — NVIDIA DeepStream (YOLO26 + Smart VMS)

Hệ thống AI phát hiện đám đông (**Crowd Detection**) chạy trên nền **NVIDIA DeepStream 8.0** (nhánh `deepstream`), chuyển đổi từ kiến trúc `FFmpeg + PyTorch + ByteTrack` cũ (`src/`) sang pipeline GPU end-to-end chuẩn hóa theo template DeepStream của team, giữ nguyên **100% giao thức tích hợp Smart VMS** (MQTT WebSocket + MinIO S3).

> **Tài liệu liên quan:**
> - [docs/DEEPSTREAM_DOCKER_GUIDE.md](docs/DEEPSTREAM_DOCKER_GUIDE.md): Hướng dẫn đọc-hiểu toàn bộ hệ thống DeepStream & Docker từng bước dành cho người mới.
> - [docs/TECHNICAL_GUIDE.md](docs/TECHNICAL_GUIDE.md): Kiến trúc chi tiết, giải thuật phân cụm 2.5D & `CrowdPersistence`, cách đọc log `Pipeline perf`, bảng tinh chỉnh độ nhạy / VRAM / độ trễ.
> - [AI_MODULES_MQTT.md](AI_MODULES_MQTT.md): Giao thức MQTT Smart VMS, hợp đồng payload `CROWD_DETECTION`, và hướng dẫn upload ảnh trực tiếp MinIO S3 (`PutObject`).

---

## Mục lục

1. [Phần 1 — Kế hoạch chuyển đổi dự kiến (Migration Plan)](#phần-1--kế-hoạch-chuyển-đổi-dự-kiến-migration-plan)
2. [Phần 2 — Báo cáo những gì đã thay đổi trong hệ thống](#phần-2--báo-cáo-những-gì-đã-thay-đổi-trong-hệ-thống)
3. [Phần 3 — Hướng dẫn sử dụng & Triển khai chi tiết (kèm giải thích)](#phần-3--hướng-dẫn-sử-dụng--triển-khai-chi-tiết-kèm-giải-thích)
4. [Phần 4 — Xử lý sự cố thường gặp (Troubleshooting)](#phần-4--xử-lý-sự-cố-thường-gặp-troubleshooting)

---

## Phần 1 — Kế hoạch chuyển đổi dự kiến (Migration Plan)

### 1.1. Mục tiêu & Bài toán đặt ra
- Chuyển đổi toàn bộ project `crowded_detection` sang định dạng **NVIDIA DeepStream** để triển khai production ổn định 24/7 với độ trễ thấp.
- Dùng model **YOLO26** tự train (`24_nov.pt`, `imgsz=1280`, **1 class `person`**).
- Bảo toàn tuyệt đối giao thức **Smart VMS** đã chạy ổn định: nhận danh sách camera động qua MQTT WebSocket (`smart_vms/cameras/zone/{ZONE_ID}`), gửi BBox realtime QoS 0 (`smart_vms/ai/bbox/{camera_code}`), upload ảnh MinIO S3 (`boto3`), và phát sự kiện QoS 1 (`smart_vms/ai_events/CROWD_DETECTION`).
- Tối ưu tài nguyên cho GPU production **NVIDIA RTX A400 4GB VRAM** trong điều kiện chưa cố định trước số lượng camera.

### 1.2. Phân tích 6 khác biệt cốt lõi so với template YOLO11

| Khía cạnh | Template YOLO11 gốc | `crowded_detection` gốc (`src/`) | Thiết kế chuyển đổi |
|---|---|---|---|
| **1. Nguồn camera** | Tĩnh (`cameras.yaml` / REST API), đổi cam phải restart container | Động qua MQTT WebSocket (`CameraManager._reconcile`) | Hỗ trợ **cả 2**: `CAMERA_SOURCE=mqtt` (hot-add/remove trực tiếp vào `nvstreammux`) và `CAMERA_SOURCE=file` (test offline) |
| **2. Model AI** | YOLO11 COCO 80 class (`imgsz=640`, `filter-out-class-ids`) | YOLO26 custom **1 class `person`** (`24_nov.pt`, `imgsz=1280`, `conf=0.7`) | Tạo [tools/export_yolo26.sh](tools/export_yolo26.sh), [labels.txt](resources/ds/labels.txt) 1 class `person`, bỏ `filter-out-class-ids`, hỗ trợ `cluster-mode=2` (`end2end=False`) hoặc `4` (`end2end=True`) |
| **3. Tracking** | `nvtracker` NvDCF (`maxTargetsPerStream: 20`) | `BYTETracker` chạy trên CPU Python | Chuyển sang `nvtracker` GPU, nâng `maxTargetsPerStream: 100` (NvDCF) và cung cấp thêm preset siêu nhẹ [config_tracker_IOU.yml](resources/ds/config_tracker_IOU.yml) (`120` targets) |
| **4. Nghiệp vụ Python** | `ThreadPersonTracker` đếm 1 người qua N frame | `ProximityEvaluator` (2.5D `y_scale`) + `CrowdPersistence` (`30s`, grace `3.5s`, hold `3.0s`, EMA `0.35`, repeat `180s`) | Giữ nguyên **100% thuật toán** phân cụm & xác thực đám đông, tách thành package `main_app/core/` độc lập GPU để unit test được |
| **5. Giao thức đầu ra** | HTTP POST JSON + OAuth2 (`ThreadToken`) | MQTT WS BBox QoS 0 + MinIO S3 `boto3` + MQTT Event QoS 1 | Bỏ `ThreadToken`/HTTP API; giữ nguyên topic/QoS/S3 key giờ VN UTC+7; thêm throttle BBox `10 Hz` tránh nghẽn broker |
| **6. Bộ nhớ & Copy Frame** | Copy frame ở probe mỗi khi có 1 người | Chỉ cần ảnh khi đủ persistence `30s` (hoặc bật debug) | **Smart zero-copy probe**: chỉ copy `NvBufSurface` khi `needs_frame=True` hoặc số người đạt `>= min_persons` |

### 1.3. Kiến trúc hệ thống sau chuyển đổi

```mermaid
flowchart TD
    subgraph VMS["Smart VMS Core (Giu nguyen 100% giao thuc)"]
        MQTT_CAM["MQTT WS: smart_vms/cameras/zone/ZONE_ID"]
        MQTT_BBOX["MQTT WS: smart_vms/ai/bbox/camera_code (QoS 0)"]
        S3["MinIO S3: PutObject vms-captures/crowd/..."]
        MQTT_EVT["MQTT WS: smart_vms/ai_events/CROWD_DETECTION (QoS 1)"]
    end

    subgraph DS["DeepStream GPU Pipeline (main_app/controller/ds_controller.py)"]
        SRC["source-bin-0..K (nvurisrcbin TCP, latency=100ms, drop-on-latency)"] --> MUX["nvstreammux (1280x720, batch=4, attach-sys-ts)"]
        MUX --> Q1["queue-pgie (max=1, leaky=2)"]
        Q1 --> PGIE["nvinfer (YOLO26 TensorRT FP16, 1 class person)"]
        PGIE --> TRK["nvtracker (NvDCF / IOU, maxTargetsPerStream=100..120)"]
        TRK --> Q2["queue-main (max=1, leaky=2)"]
        Q2 --> CONV["nvvideoconvert (NVMM CUDA_UNIFIED) -> capsfilter (RGBA)"]
        CONV --> PROBE["Pad Probe: tiler_sink_pad_buffer_probe (Smart Frame Copy + captured_at)"]
        PROBE --> FAKE["fakesink (sync=0, qos=0)"]
        TRK -. "IS_STREAM=true (tuy chon)" .-> RTMP["StreamOutputManager: nvstreamdemux -> nvdsosd -> H264 -> RTMP"]
    end

    subgraph PY["Tang Nghiep vu Python (main_app/)"]
        CM["VmsMqttService + CameraManager (_reconcile)"]
        MQTT_CAM --> CM
        CM -- "GLib.idle_add: request_add/remove_camera" --> DS

        PROBE -- "LatestFrameSlot (ghi de frame moi nhat, drop >0.4s)" --> TCW["ThreadCrowdWorker (1 thread / camera)"]
        TCW --> PROX["ProximityEvaluator (phan cum 2.5D)"]
        PROX --> PERS["CrowdPersistence (30s, grace 3.5s, hold 3s, EMA, repeat 180s)"]
        PERS -- "BBox 0..1 (max 10Hz)" --> MQTT_BBOX
        PERS -- "sig_crowd (DirectConnection)" --> TEV["ThreadCrowdEvent (Queue + ThreadPool S3/MQTT)"]
        TEV --> S3
        TEV -- "Sau khi S3 OK" --> MQTT_EVT
        TEV -- "complete_publish(track_ids, ok)" --> TCW
    end
```

### 1.4. Lộ trình 6 giai đoạn thực hiện
1. **Giai đoạn 1**: Tạo nhánh git `deepstream`, dọn bỏ `src/` cũ & thư mục copy template, cập nhật [.gitignore](.gitignore), copy plugin parser `nvdsinfer_custom_impl_Yolo/`.
2. **Giai đoạn 2**: Xây dựng [Dockerfile](Dockerfile), [docker-compose.yml](docker-compose.yml), [.env.example](.env.example), [build.sh](build.sh) (đổi toàn bộ tham chiếu sang `quanphan`) và bộ script [tools/](tools/).
3. **Giai đoạn 3**: Xây dựng cấu hình DeepStream & tham số tối ưu cho RTX A400 4GB ([main.yaml](resources/configs/main.yaml), [param_config.yaml](resources/param_config.yaml), [pgie_config_yolo26.txt](resources/ds/pgie_config_yolo26.txt), tracker NvDCF/IOU).
4. **Giai đoạn 4**: Chuyển đổi models, helpers, thuật toán thuần (`main_app/core/`) và dịch vụ Smart VMS (`main_app/services/`).
5. **Giai đoạn 5**: Xây dựng `ThreadCrowdWorker`, `ThreadCrowdEvent`, `DeepStreamPipeline` (hỗ trợ hot-add/remove & 0-camera startup), `MainController`, [main.py](main.py).
6. **Giai đoạn 6**: Viết unit & integration tests ([tests/test_crowd_pipeline.py](tests/test_crowd_pipeline.py)), kiểm chứng trên Windows và chuẩn bị checklist test trên server GPU Linux.

---

## Phần 2 — Báo cáo những gì đã thay đổi trong hệ thống

### 2.1. So sánh Trước và Sau chuyển đổi

| Thành phần | Trước (nhánh `master` / `src/`) | Sau (nhánh `deepstream` / `main_app/`) | Tác động |
|---|---|---|---|
| **Đọc & giải mã RTSP** | `FFmpegFrameGrabber`: mở subprocess `ffmpeg` cho từng camera, giải mã CPU ra raw BGR24 qua pipe | `nvurisrcbin` (`NVDEC` phần cứng trên GPU) + `select-rtp-protocol=4` (TCP) + reconnect 3 lớp | Giảm mạnh tải CPU khi đọc nhiều camera; không copy pixel qua OS pipe |
| **Inference AI** | `PersonDetector` (Ultralytics `model.predict()` tuần tự sau `_INFERENCE_SEMAPHORE=1`) | `nvinfer` (TensorRT FP16 C++/CUDA) chạy batch trực tiếp trên VRAM (`NVMM`) | Loại bỏ GIL & semaphore tuần tự, xử lý song song theo batch GPU |
| **Tracking** | `BYTETracker` (Python/NumPy trên CPU) | `nvtracker` (`libnvds_nvmultiobjecttracker.so` - NvDCF hoặc IOU) | Gán ID ngay trên pipeline DeepStream trước khi đưa dữ liệu về Python |
| **Cấu trúc code** | Logic trộn chung trong `src/camera_worker.py` (1662 dòng) | Tách lớp rõ ràng theo template: `models/`, `helpers/`, `core/`, `services/`, `threads/`, `controller/` | Dễ bảo trì, unit test `core/` không cần GPU, giữ nguyên chuẩn team |
| **Quản lý camera** | Chỉ nhận từ MQTT (`CameraManager`) | Giữ nguyên `CAMERA_SOURCE=mqtt` (hot-add/remove qua `GLib.idle_add`) **+** thêm `CAMERA_SOURCE=file` (`cameras.yaml`) | Vừa chạy production Smart VMS, vừa test offline từng video/RTSP cực nhanh |
| **Hạ tầng triển khai** | Chạy trực tiếp Python `.venv` trên host | Docker Compose GPU (`quanphan/deepstream-crowd:8.0`) + Watchdog `check_service.py` + `check_fps.py` + Nuitka `build.sh` | Đóng gói đồng nhất môi trường CUDA/TensorRT/DeepStream 8.0 |

### 2.2. Ánh xạ chi tiết file cũ → file mới

```text
crowded_detection/
├── main.py                                  # Điểm vào: QCoreApplication + MainController + SIGINT/SIGTERM
├── Dockerfile                               # Kế thừa huyquang/deepstream-app:8.0 + cài boto3, paho-mqtt, dotenv, PyYAML
├── docker-compose.yml                       # Service crowd-ds-g1 (GPU 0), hỗ trợ đa GPU (crowd-ds-g2)
├── .env.example                             # Mẫu đầy đủ biến môi trường Smart VMS + DeepStream
├── requirements.txt                         # Danh sách thư viện Python bổ sung
├── build.sh                                 # Build binary Nuitka trong container (tuỳ chọn)
├── ruff.toml                                # Quy tắc lint Python
├── docs/
│   ├── DEEPSTREAM_DOCKER_GUIDE.md           # Lộ trình đọc-hiểu DeepStream & Docker 7 bước cho người mới
│   ├── TECHNICAL_GUIDE.md                   # Kiến trúc chi tiết, thuật toán 2.5D, cách đọc log & tuning
│   ├── build-nuitka.md                      # Hướng dẫn đóng gói binary
│   └── systemd-fps-tracer.md                # Hướng dẫn chạy check_fps.py dạng systemd service
├── tools/
│   ├── export_yolo26.sh                     # Export YOLO26 (.pt -> .onnx dynamic) + kiểm tra end2end
│   ├── check_fps.py                         # Theo dõi FPS từng camera qua docker logs -> logs/camera_fps.log
│   ├── check_service.py                     # Watchdog tự restart container GPU khi CPU thấp bất thường
│   └── class_filter.py                      # Công cụ sinh filter-out-class-ids (khi đổi sang model multi-class)
├── resources/
│   ├── configs/
│   │   ├── main.yaml                        # Cấu hình kết nối & chế độ chạy (ghi đè bằng .env)
│   │   └── cameras.example.yaml             # Mẫu danh sách camera khi CAMERA_SOURCE=file
│   ├── param_config.yaml                    # Toàn bộ tham số DeepStream + Proximity + Crowd + BBox + Debug
│   └── ds/
│       ├── pgie_config_yolo26.txt           # Cấu hình nvinfer cho 24_nov.onnx (1 class person, FP16)
│       ├── labels.txt                       # 1 class: person
│       ├── config_tracker_NvDCF_perf.yml    # Tracker NvDCF tối ưu 4GB VRAM (100 targets/cam)
│       ├── config_tracker_IOU.yml           # Tracker IOU siêu nhẹ VRAM (120 targets/cam)
│       ├── nvdsinfer_custom_impl_Yolo/      # Source C++/CUDA parser YOLO cho nvinfer
│       └── models/                          # Chứa .onnx và .engine (không commit vào git)
├── main_app/
│   ├── models/
│   │   ├── main_config.py                   # Thay phần kết nối .env của src/config.py
│   │   ├── param_config.py                  # Thay phần tham số AI/Crowd + validation của src/config.py
│   │   ├── camera_config.py                 # CameraConfig (slot index, id, code, rtsp, roi, needs_frame)
│   │   └── crowd_event.py                   # Payload JSON chuẩn Smart VMS + severity
│   ├── helpers/
│   │   ├── ds.py                            # pyds.get_nvds_buf_surface wrapper
│   │   ├── ds_metrics.py                    # DeepStreamMetrics: đo read_gap, decode, mux, infer, track, conv
│   │   ├── frame_slot.py                    # LatestFrameSlot: 1-slot ghi đè, luôn xử lý frame tươi nhất
│   │   ├── log.py                           # RotatingFileHandler + MaskCredentials (src/setup_logging.py) + tlog
│   │   ├── event_log.py                     # Ghi log sự kiện & lưu payload lỗi ra logs/event-error-payloads/
│   │   └── utils.py                         # ROI polygon check, RGBA->BGR, JPEG encode, prune files
│   ├── core/
│   │   ├── proximity.py                     # Nguyên bản ProximityEvaluator từ src/analyze.py
│   │   ├── crowd_persistence.py             # Tách từ src/camera_worker.py (CrowdPersistence, EMA, grace, hold)
│   │   └── crowd_formatter.py               # Tách từ src/camera_worker.py (_build_bbox_detections, annotate)
│   ├── services/
│   │   ├── s3_storage.py                    # Nguyên bản upload MinIO S3 (boto3 SigV4) từ src/publisher.py
│   │   ├── vms_mqtt.py                      # Hợp nhất src/mqtt_client.py + src/camera_manager.py + publish MQTT
│   │   └── camera_source.py                 # Nạp cameras.yaml khi CAMERA_SOURCE=file
│   ├── threads/
│   │   ├── thread_crowd_worker.py           # Thay vòng lặp AI trong src/camera_worker.py (nhận metadata từ probe)
│   │   └── thread_crowd_event.py            # ThreadPool async upload MinIO S3 + publish MQTT QoS 1 + retry callback
│   └── controller/
│       ├── main_controller.py               # Quản lý slot pool, khởi tạo pipeline & nối MQTT/File cameras
│       ├── ds_controller.py                 # DeepStreamPipeline (fixed max_batch_size, hot-add/remove, 3-layer recovery)
│       ├── camera_controller.py             # Bọc ThreadCrowdWorker + DirectConnection tới ThreadCrowdEvent
│       └── stream_controller.py             # Nhánh debug RTMP tùy chọn (IS_STREAM=true)
└── tests/
    └── test_crowd_pipeline.py               # Unit & integration tests chạy trên Python không cần GPU
```

### 2.3. Các kỹ thuật tối ưu cho GPU RTX A400 4GB VRAM

Vì server dùng **RTX A400 4GB VRAM**, model train ở **`imgsz=1280`**, và chưa chốt số lượng camera cố định, các tối ưu sau đã được áp dụng sẵn trong cấu hình và code:

1. **Cố định `max_batch_size = 4` (không ép lại theo số camera đang chạy)**:
   - Cả `nvstreammux.batch-size` và `pgie.batch-size` giữ nguyên giá trị `4` (điều chỉnh được qua `MAX_BATCH_SIZE` trong `.env`).
   - Nhờ vậy chỉ build **1 file `.engine` duy nhất**, cho phép thêm/xóa camera động từ Smart VMS MQTT (`1..4` camera) mà **không bị rebuild TensorRT engine** hay khởi động lại container.
2. **Chuẩn hóa `streammux` ở `1280×720` + `buffer-pool-size=4` + `num-extra-surfaces=1`**:
   - Khớp chiều ngang `1280` của model (`imgsz=1280` với `maintain-aspect-ratio=1`, `symmetric-padding=1`) mà giảm **2.25 lần** lượng VRAM mỗi buffer so với `1920×1080`.
   - Giới hạn pool decode (`num-extra-surfaces=1`) và `buffer-pool-size=4` giúp giữ mức tiêu thụ VRAM ổn định, tránh OOM khi nhiều luồng H.265/1080p đổ vào cùng lúc.
3. **Ép TensorRT `FP16` (`network-mode=2`) & `workspace-size=512` (MB)**:
   - Giảm một nửa VRAM trọng số/activation so với FP32 và giới hạn bộ nhớ tạm TensorRT trong ngưỡng an toàn của card 4GB.
4. **Smart Zero-Copy Frame tại Probe (`tiler_sink_pad_buffer_probe`)**:
   - Bình thường khi khung hình có ít hơn `crowd.min_persons` (`5` người) và không có cụm đang theo dõi, **probe KHÔNG gọi `get_surface_from_buffer` và KHÔNG copy ảnh từ GPU về CPU**.
   - Chỉ khi `qualifying_count >= 5` hoặc `camera.needs_frame == True` (hoặc bật debug), probe mới copy frame RGBA — giảm tải CPU/RAM và băng thông PCIe gần như về 0 trong thời gian bình thường.
5. **NvDCF gọn nhẹ (`featureImgSizeLevel=1`) & Preset dự phòng IOU thuần**:
   - [config_tracker_NvDCF_perf.yml](resources/ds/config_tracker_NvDCF_perf.yml) giảm `featureImgSizeLevel` từ `2` xuống `1` và nâng `maxTargetsPerStream` từ `20` lên `100` để không rớt ID trong đám đông.
   - Kèm sẵn [config_tracker_IOU.yml](resources/ds/config_tracker_IOU.yml) (`visualTrackerType: 0`, `120` targets) tốn gần như **0 MB VRAM** phụ trợ nếu bạn cần tăng số camera trên cùng 1 card A400.
6. **Throttle gửi BBox MQTT (`publish_max_fps: 10.0`)**:
   - Web VMS xóa khung BBox sau `0.35s` không có bản tin mới; gửi ở `10 Hz` (100ms/lần) giữ giao diện mượt mà trong khi giảm 2.5–3 lần số gói JSON bắn lên MQTT Broker khi camera chạy 25–30 FPS (vẫn gửi tức thì mỗi khi trạng thái đám đông thay đổi).
7. **Ép `select-rtp-protocol=4` (RTP over TCP)**:
   - Ngăn mất gói UDP gây vỡ hình và lỗi H.265 reference frame ngay bên trong `nvurisrcbin`.
8. **Pipeline độ trễ thấp, chống burst FPS & trễ BBox trên Smart VMS**:
   - **Hạ `rtspsrc` jitterbuffer (`reconnect.rtsp_latency_ms: 100`)**: mặc định `rtspsrc` đệm `2000ms` dễ tích lũy frame cũ rồi xả dồn khiến log `fps` vượt 15 FPS dù luồng RTSP cố định 15 FPS. `ds_controller.py` gắn signal `deep-element-added` để ép trực tiếp `latency` + `drop-on-latency=True` xuống cả `rtspsrc` và `rtpjitterbuffer`.
   - **Leaky queues (`max-size-buffers=1, leaky=2`)**: đặt trước `nvinfer` (`queue-pgie`) và trước `nvvideoconvert` (`queue-main`) để luôn xả batch cũ nhất khi GPU chậm nhịp, đồng thời đặt `nvstreammux` với `attach-sys-ts=True`, `sync-inputs=False`, `max-latency=0`.
   - **`LatestFrameSlot` + lọc tuổi frame (`bbox.max_frame_age_seconds: 0.40`)**: thay cho `queue.Queue` FIFO; probe luôn ghi đè `_latest`, worker luôn lấy frame tươi nhất và hủy frame quá `0.40s`.
   - **Đo chi tiết từng công đoạn DeepStream (`debug.ds_metrics_enabled: true`)**: [ds_metrics.py](main_app/helpers/ds_metrics.py) gắn probe đo riêng `src_fps`, `dec_fps`, `ds_drop`, và thời gian `avg/max ms` của từng tầng (`read_gap`, `decode`, `mux`, `q_pgie`, `infer`, `track`, `conv`, `copy`, `ds_total`) ngay trong log `Pipeline perf` (chi tiết cách đọc trong [docs/TECHNICAL_GUIDE.md](docs/TECHNICAL_GUIDE.md)).
9. **Khắc phục lỗi MinIO S3 `SignatureDoesNotMatch` trên `botocore >= 1.36` & Tái sử dụng Engine**:
   - `s3_storage.py` và `Dockerfile` cấu hình `request_checksum_calculation="when_required"` + `response_checksum_validation="when_required"` (tránh header checksum mới của `botocore >= 1.36` làm MinIO trả HTTP 403), đồng thời throttle việc lưu file JSON lỗi mỗi 60s để tránh ngập `logs/event-error-payloads/`.
   - `pgie_config_yolo26.txt` trỏ `model-engine-file=../../model_b4_gpu0_fp16.engine` khớp đường dẫn xuất mặc định của `NvDsInferYoloCudaEngineGet`, giúp khởi động lại container chỉ mất ~2 giây.

### 2.4. Kết quả kiểm thử đã chạy trên môi trường phát triển
- Toàn bộ file Python trong `main.py`, `main_app/`, `tools/`, `tests/` đã được kiểm tra cú pháp (`py_compile`).
- Bộ test tự động [tests/test_crowd_pipeline.py](tests/test_crowd_pipeline.py) kiểm chứng thành công các thành phần lõi (`ProximityEvaluator`, `CrowdPersistence` với grace/retry/repeat, `build_bbox_detections`, `CameraManager._reconcile`, validation `paramConfig`, và luồng `ThreadCrowdWorker` → `sig_crowd` → `ThreadCrowdEvent`).

---

## Phần 3 — Hướng dẫn sử dụng & Triển khai chi tiết (kèm giải thích)

### 3.1. Yêu cầu hệ thống
- **Server Production**: Linux có GPU NVIDIA (vd RTX A400 4GB), NVIDIA Driver, Docker Engine, NVIDIA Container Toolkit.
- **Base Docker Image**: `huyquang/deepstream-app:8.0` (chứa sẵn DeepStream 8.0, CUDA 12.8, TensorRT, `pyds`, `PyGObject`, `PyQt5`, `OpenCV`).
- **Máy export ONNX** (có thể chạy trên laptop CPU Linux/WSL2): Python 3.10–3.13, `git`, `curl`.

---

### 3.2. Bước 0 — Build Docker Image cho Crowd Detection

File [Dockerfile](Dockerfile) dùng `huyquang/deepstream-app:8.0` làm nền và cài thêm các thư viện riêng của Smart VMS (`boto3`, `botocore`, `python-dotenv`, `paho-mqtt>=2.0.0`, `PyYAML`).

```bash
docker compose build
```

> **Giải thích**: Đóng gói các thư viện Smart VMS trực tiếp vào image `quanphan/deepstream-crowd:8.0` giúp container khởi động lại (`restart: unless-stopped` hoặc watchdog `check_service.py`) chạy ngay tức thì mà không phải `pip install` lại mỗi lần bật container.

---

### 3.3. Bước 1 — Export model YOLO26 (`24_nov.pt`, `imgsz=1280`) sang ONNX

Chép file `24_nov.pt` vào `resources/runs/train/weights/24_nov.pt` (hoặc `resources/ds/models/24_nov.pt`), rồi chạy:

```bash
chmod +x tools/export_yolo26.sh build.sh
tools/export_yolo26.sh 24_nov 1280
```

Hoặc truyền trực tiếp đường dẫn tới file `.pt`:

```bash
tools/export_yolo26.sh /duong/dan/toi/24_nov.pt 1280
```

**Script tự động làm 3 việc quan trọng:**
1. Dùng trực tiếp [tools/export_yolo26.py](tools/export_yolo26.py) (tương thích Ultralytics `8.4.x`, xử lý chuẩn cả 2 nhánh `one2many`/`one2one` trước khi `fuse()`, tự ép `dynamo=False` để tránh lỗi `KeyError: 'feats'` hay `onnxscript`).
2. **In thông tin checkpoint `.pt`** ở bước `[4/4]`: `nc`, `names`, `end2end`, `train_imgsz` và verify ONNX bằng `onnxruntime`.
3. Xuất ra file `resources/ds/models/24_nov.onnx` với **`--dynamic` (batch động)** và **`--simplify`** ở kích thước `1280×1280`.

> **LƯU Ý RẤT QUAN TRỌNG VỀ `cluster-mode` CỦA YOLO26:**
> Hãy nhìn dòng log `[HINT]` ở bước `[4/4]` của `export_yolo26.sh`:
> - Nếu in ra **`end2end=False`** (giống `final.pt`/`final2.pt`): model xuất tensor thô cần NMS ngoài → giữ nguyên **`cluster-mode=2`** trong [resources/ds/pgie_config_yolo26.txt](resources/ds/pgie_config_yolo26.txt).
> - Nếu in ra **`end2end=True`** (kiến trúc NMS-free mặc định của một số bản YOLO26): model đã tự lọc NMS bên trong mạng → **bắt buộc đổi sang `cluster-mode=4`** trong [resources/ds/pgie_config_yolo26.txt](resources/ds/pgie_config_yolo26.txt) để DeepStream không chạy NMS chồng lên lần nữa.

#### Thay model `.pt` mới (sau này khi nâng cấp trọng số)
Khi có file trọng số mới (ví dụ `model_moi.pt`), thực hiện đủ 5 bước sau:
1. Chép `model_moi.pt` vào `resources/ds/models/` (hoặc `resources/runs/train/weights/`).
2. Export sang ONNX:
   ```bash
   tools/export_yolo26.sh model_moi 1280
   ```
   Kiểm tra dòng `[HINT]` in ra (`end2end=False` → `cluster-mode=2`, `end2end=True` → `cluster-mode=4`).
3. Mở [resources/ds/pgie_config_yolo26.txt](resources/ds/pgie_config_yolo26.txt), sửa `onnx-file=models/model_moi.onnx` (và `cluster-mode` nếu khác model cũ).
4. **Bắt buộc xóa file `.engine` cũ** trước khi chạy lại (nếu không, DeepStream sẽ nạp lại engine của model cũ):
   ```bash
   rm -f model_b*_gpu*.engine
   ```
5. Khởi động lại container để DeepStream tự build engine mới 1 lần rồi cache tại `/project/model_b4_gpu0_fp16.engine`:
   ```bash
   docker compose restart crowd-ds-g1
   ```

---

### 3.4. Bước 2 — Build thư viện parser YOLO C++/CUDA (1 lần cho mỗi image)

```bash
docker compose run --rm --no-deps --entrypoint "" crowd-ds-g1 \
  make -C resources/ds/nvdsinfer_custom_impl_Yolo CUDA_VER=12.8 clean all
```

> **Giải thích**: DeepStream `nvinfer` chạy hoàn toàn bằng C++. Lệnh này bỏ qua entrypoint mặc định của NVIDIA (`--entrypoint ""`) để gọi thẳng `make`, biên dịch mã nguồn trong [resources/ds/nvdsinfer_custom_impl_Yolo/](resources/ds/nvdsinfer_custom_impl_Yolo/) thành file `libnvdsinfer_custom_impl_Yolo.so` (đã được gitignore). File `.so` này chịu trách nhiệm tạo TensorRT engine từ ONNX và giải mã các box đầu ra cho `pgie`. Nếu image DeepStream của bạn dùng bản CUDA khác 12.8, kiểm tra bằng `docker compose run --rm --no-deps --entrypoint "" crowd-ds-g1 ls -d /usr/local/cuda*` rồi sửa `CUDA_VER`.

---

### 3.5. Bước 3 — Cấu hình hệ thống

#### a) Biến môi trường `.env`
Nếu bạn đã có sẵn file `.env` từ phiên bản cũ (`ZONE_ID`, `ORG_ID`, `MODULE`, `MQTT_*`, `VMS_S3_*`), hệ thống mới **tương thích ngược 100%** với file `.env` đó! Bạn chỉ cần kiểm tra/bổ sung thêm khi cần (tham khảo [.env.example](.env.example)):

```ini
CAMERA_SOURCE=mqtt          # mqtt (Production VMS) | file (Test offline)
EVENT_ENABLED=true          # false nếu muốn chạy thử không đẩy lên S3/MQTT event
# MAX_BATCH_SIZE=4          # tăng/giảm số camera tối đa trên 1 GPU nếu cần
```

#### b) Bảng giải thích các file cấu hình chính

| File | Mục đích | Khi nào cần sửa? |
|---|---|---|
| [resources/configs/main.yaml](resources/configs/main.yaml) | Giá trị mặc định cho kết nối Smart VMS, `CAMERA_SOURCE`, `IS_STREAM`, `LOG_LEVEL` (mọi key bị `.env` ghi đè) | Khi đổi chế độ chạy mặc định hoặc thêm biến cấu hình kết nối |
| [resources/param_config.yaml](resources/param_config.yaml) | Toàn bộ tham số kỹ thuật: `model`, `streammux`, `tracker`, `reconnect`, `proximity`, `crowd`, `bbox`, `debug` | Khi tinh chỉnh độ nhạy đám đông (`alpha`, `y_scale`, `min_persons`, `persistence_seconds`) hoặc tối ưu GPU |
| [resources/ds/pgie_config_yolo26.txt](resources/ds/pgie_config_yolo26.txt) | Cấu hình model YOLO26 cho plugin `nvinfer` | Khi đổi tên file `.onnx`, đổi `cluster-mode` (`2`/`4`), hoặc chỉnh `interval` để giảm tải GPU |
| [resources/ds/config_tracker_NvDCF_perf.yml](resources/ds/config_tracker_NvDCF_perf.yml) | Cấu hình tracker NvDCF | Khi tinh chỉnh khả năng giữ ID trong đám đông hoặc đổi sang [config_tracker_IOU.yml](resources/ds/config_tracker_IOU.yml) |

> **4 cặp tham số bắt buộc phải khớp nhau:**
> 1. `pgie_config_yolo26.txt` (`batch-size`) ↔ `param_config.yaml` (`streammux.batch_size` hoặc `MAX_BATCH_SIZE`) ↔ hậu tố `_b<batch>_` trong `model-engine-file`. *(Trong code, `ds_controller.py` tự đồng bộ `pgie.batch-size = max_batch_size` nếu lệch).*
> 2. `pgie_config_yolo26.txt` (`num-detected-classes=1`) ↔ `labels.txt` (`person`) ↔ `param_config.yaml` (`model.class_ids: [0]`).
> 3. `param_config.yaml` (`streammux.width: 1280`, `height: 720`) ↔ tọa độ `roi` trong `cameras.yaml` (nếu có đặt ROI).
> 4. `docker-compose.yml` (`container_name: crowd-ds-g1`) ↔ tên service `crowd-ds-g1` (để `tools/check_service.py` đọc đúng `docker stats`).

---

### 3.6. Bước 4 — Chạy hệ thống

#### Chế độ A: Production — Kết nối Smart VMS (`CAMERA_SOURCE=mqtt`)

Đảm bảo trong `.env` có `CAMERA_SOURCE=mqtt` (hoặc không đặt, vì `main.yaml` mặc định là `mqtt`), đầy đủ `ZONE_ID`, `ORG_ID`, `MQTT_*`, `VMS_S3_*`:

```bash
docker compose up -d
docker compose logs -f crowd-ds-g1
```

**Cơ chế vận hành:**
1. Lần chạy đầu tiên, DeepStream tự biên dịch `24_nov.onnx` sang `/project/model_b4_gpu0_fp16.engine` (mất vài phút trên RTX A400; từ lần sau khởi động nạp lại trong ~2 giây).
2. Container giữ pipeline sẵn sàng và kết nối MQTT WebSocket tới `smart_vms/cameras/zone/{ZONE_ID}` (**không** gửi `getdevice`).
3. Ngay khi nhận retained message (hoặc khi admin bật/tắt/đổi URL camera trên Web VMS), `MainController` tự cấp/thu hồi slot `0..max_batch_size-1` và **thêm/gỡ nóng camera vào pipeline đang chạy** mà không làm gián đoạn các camera còn lại.
4. Khi phát hiện cụm `>= 5` người đứng gần nhau liên tục `>= 30s`, `ThreadCrowdWorker` vẽ khung đỏ lên bản copy của frame RGBA, nén JPEG và đẩy sang `ThreadCrowdEvent` để upload lên MinIO S3 rồi publish lên `smart_vms/ai_events/CROWD_DETECTION` (QoS 1).

#### Chế độ B: Test Offline với file video hoặc RTSP cục bộ (`CAMERA_SOURCE=file`)

Rất hữu ích khi muốn test model `24_nov.onnx` trên video ghi sẵn trong `resources/recordings/` trước khi nối vào VMS thật:

```bash
cp resources/configs/cameras.example.yaml resources/configs/cameras.yaml
# Sửa cameras.yaml trỏ tới RTSP hoặc file:///project/resources/recordings/test_model.mp4
```

Trong `.env`, đặt tạm `CAMERA_SOURCE=file` (nếu chưa muốn bắn MQTT thật thì để `EVENT_ENABLED=false` hoặc để trống `MQTT_HOST`), rồi chạy:

```bash
docker compose up -d
docker compose logs -f crowd-ds-g1
```

Các log và payload test sẽ được ghi ra:
- `logs/app.log` (log hệ thống xoay vòng 5MB × 3 file, đã che mật khẩu RTSP)
- `logs/event_logs/<ngày>.log` (lịch sử sự kiện + trạng thái gửi / dry-run)
- `logs/event-error-payloads/<ngày>/` (payload JSON giữ lại nếu upload S3 / publish MQTT thất bại)

---

### 3.7. Bước 5 — Giám sát, Tinh chỉnh tải cho RTX A400 4GB & Vận hành

#### Theo dõi FPS & Watchdog ngoài host
```bash
# Kiểm tra FPS từng camera ghi ra logs/camera_fps.log
python3 tools/check_fps.py --interval 30

# Chạy watchdog tự restart container nếu pipeline treo (CPU <= 10% liên tiếp 3 phút)
python3 tools/check_service.py
```
Để chạy `check_fps.py` tự động cùng hệ điều hành, xem [docs/systemd-fps-tracer.md](docs/systemd-fps-tracer.md).

#### Hướng dẫn tinh chỉnh nếu chạy nhiều camera vượt tải RTX A400 4GB VRAM
Nếu bạn chạy 4 camera trở lên hoặc nhận thấy FPS tụt / VRAM sát ngưỡng 4GB (`nvidia-smi`):

1. **Cách 1 (Giữ NvDCF, bỏ qua frame xen kẽ — khuyên dùng đầu tiên)**:
   Mở [resources/ds/pgie_config_yolo26.txt](resources/ds/pgie_config_yolo26.txt), đổi `interval=0` → `interval=1` (YOLO chạy mỗi 2 frame; các frame ở giữa `nvtracker` tự nội suy vị trí rất mượt, giảm ~45% tải GPU).
2. **Cách 2 (Chuyển sang Tracker IOU siêu nhẹ VRAM)**:
   Mở [resources/param_config.yaml](resources/param_config.yaml), đổi:
   ```yaml
   ll_config_file: resources/ds/config_tracker_IOU.yml
   ```
   Tiết kiệm đáng kể VRAM khi cảnh có hàng chục người trên mỗi camera.
3. **Cách 3 (Điều chỉnh số slot `max_batch_size` / Tách nhiều container)**:
   - Nếu 1 GPU RTX A400 chạy tối ưu `3`–`4` camera `imgsz=1280` và bạn có nhiều camera hơn trong 1 Zone (hoặc có nhiều GPU), nhân bản service `crowd-ds-g1` thành `crowd-ds-g2` trong [docker-compose.yml](docker-compose.yml) và phân chia danh sách bằng `CAMERA_CODES=CAM_01,CAM_02,CAM_03,CAM_04` cho container 1 và `CAMERA_CODES=CAM_05,...` cho container 2.
4. **Bật stream debug RTMP (chỉ dùng khi debug)**:
   Đặt `IS_STREAM=true` và `STREAM_URL=rtmp://<media-server>:1935/live` trong `.env`. Lưu ý nhánh này bật thêm `nvdsosd` + hardware encode `nvv4l2h264enc`, sẽ tốn thêm một phần VRAM trên A400.
5. **Đóng gói binary bảo mật source code (tùy chọn)**:
   Chạy `./build.sh` (chi tiết trong [docs/build-nuitka.md](docs/build-nuitka.md)).

---

## Phần 4 — Xử lý sự cố thường gặp (Troubleshooting)

| Hiện tượng | Nguyên nhân | Cách xử lý |
|---|---|---|
| Lỗi `cudaErrorMemoryAllocation` / container restart liên tục khi nạp nhiều cam | RTX A400 4GB bị tràn VRAM do `max_batch_size` quá lớn hoặc `workspace-size` cao | Giữ `MAX_BATCH_SIZE=4` (hoặc `3`), dùng `config_tracker_IOU.yml`, đặt `interval=1` trong `pgie_config_yolo26.txt`, tắt `IS_STREAM=false` |
| Không detect được người hoặc ra quá nhiều box trùng/rác | Lệch `cluster-mode` của YOLO26 (`end2end=True` nhưng để `cluster-mode=2` hoặc ngược lại) | Kiểm tra dòng `[HINT]` khi chạy `tools/export_yolo26.sh`: `end2end=False` → `cluster-mode=2`; `end2end=True` → `cluster-mode=4` |
| Lỗi không tìm thấy `libnvdsinfer_custom_impl_Yolo.so` | Chưa biên dịch thư viện parser C++ | Chạy lại Bước 2: `docker compose run --rm --no-deps --entrypoint "" crowd-ds-g1 make -C resources/ds/nvdsinfer_custom_impl_Yolo CUDA_VER=12.8 clean all` |
| Log báo `Không còn slot trống (max_batch_size=4)` | Smart VMS gửi nhiều hơn `batch_size` camera cho cùng 1 container | Tách tải sang container/GPU thứ 2 bằng `CAMERA_CODES` trong `docker-compose.yml` hoặc tăng `MAX_BATCH_SIZE` nếu GPU còn dư VRAM |
| Lần đầu khởi động đứng lâu ở `Building the TensorRT Engine` | DeepStream đang tối ưu ONNX `1280×1280` sang TensorRT FP16 cho RTX A400 | Bình thường (mất 2–5 phút ở lần đầu). Khi file `model_b4_gpu0_fp16.engine` đã sinh ra ở thư mục gốc (`pgie_config_yolo26.txt`), các lần sau nạp trong vài giây |
| Web VMS không hiện BBox hoặc BBox trễ pha | Sai `MQTT_*` / `ORG_ID` hoặc buffer RTSP/GPU tích lũy | Kiểm tra `logs/app.log` xem `MQTT connected`, `bbox_ok`, `age=...ms`; giữ `rtsp_latency_ms: 100` và `max_frame_age_seconds: 0.40` trong `param_config.yaml` |
| S3 báo `403 SignatureDoesNotMatch` khi upload snapshot | Sai `VMS_S3_SECRET_KEY` hoặc `botocore >= 1.36` tự gửi checksum header | Kiểm tra `.env`, build lại Docker image (`docker compose build`) để cập nhật `AWS_REQUEST_CHECKSUM_CALCULATION=when_required` và `s3_storage.py` |
| S3 báo `RequestTimeTooSkewed` khi upload snapshot | Đồng hồ hệ thống máy AI Edge bị lệch > 15 phút so với MinIO Server | Đồng bộ NTP trên host Linux (`timedatectl set-ntp true`) |
| Export ONNX lỗi `No module named 'onnxscript'` | PyTorch ≥ 2.5 mặc định dùng dynamo exporter | `tools/export_yolo26.sh` đã pin `torch<2.9` và tự patch `dynamo=False`; xóa `build/yolo26-export/.venv` rồi chạy lại |
