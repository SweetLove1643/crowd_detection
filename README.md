# Crowd Detection — NVIDIA DeepStream 8.0

Hệ thống AI phát hiện đám đông (**Crowd Detection**) chạy trên nền **NVIDIA DeepStream 8.0** (nhánh `deepstream`), suy luận bằng **YOLO26 TensorRT FP16** tối ưu cho GPU **RTX A400 4GB** và tích hợp **Smart VMS** (MQTT WebSocket + MinIO S3).

`NVIDIA DeepStream 8.0 · YOLO26 TensorRT FP16 · Smart VMS (MQTT WebSocket + MinIO S3) · RTX A4000 16GB`

---

## 1. Kiến trúc tổng quan

```mermaid
flowchart LR
    CAM["Camera RTSP"] --> BIN["nvurisrcbin (NVDEC, RTP/TCP)"]
    BIN --> MUX["nvstreammux (Batch GPU)"]
    MUX --> Q1["queue-pgie (leaky)"]
    Q1 --> PGIE["nvinfer (YOLO26 FP16)"]
    PGIE --> TRK["nvtracker (NvDCF / IOU)"]
    TRK --> Q2["queue-main (leaky)"]
    Q2 --> CONV["nvvideoconvert (RGBA)"]
    CONV --> PROBE["Pad Probe (Smart Copy)"]
    PROBE --> FAKE["fakesink"]

    MQTT_CAM["MQTT Camera Zone"] --> CM["CameraManager (Hot Add/Remove)"]
    CM --> BIN

    PROBE -->|"LatestFrameSlot"| CW["ThreadCrowdWorker (2.5D Cluster + Persistence)"]
    CW -->|"MQTT BBox (QoS 0)"| BBOX["Smart VMS Web BBox"]
    CW -->|"ThreadCrowdEvent"| S3["MinIO S3 (Snapshot JPEG)"]
    S3 -->|"MQTT Event (QoS 1)"| EVT["Smart VMS Event Alert"]
```

---

## 2. Cài đặt & Chạy nhanh (Quick Start)

**Yêu cầu:** Linux có GPU NVIDIA, NVIDIA Driver, Docker Engine + Compose plugin, NVIDIA Container Toolkit và base image `huyquang/deepstream-app:8.0`.

1. **Build Docker image** (đóng gói sẵn `boto3`, `paho-mqtt`, `PyYAML`, `python-dotenv` thành `quanphan/deepstream-crowd:8.0`):
   ```bash
   docker compose build
   ```
2. **Export model YOLO26** (`.pt` → `.onnx`, `imgsz=1280`):
   Chép file `.pt` vào `resources/ds/models/` (hoặc `resources/runs/train/weights/`), rồi chạy:
   ```bash
   chmod +x tools/export_yolo26.sh build.sh
   tools/export_yolo26.sh name_model 1280
   # Hoặc truyền đường dẫn trực tiếp tới file .pt:
   tools/export_yolo26.sh /duong/dan/toi/path/to/model.pt 1280
   ```
   > [!IMPORTANT]
   > Kiểm tra dòng `[HINT]` ở bước `[4/4]` của script export để khớp `cluster-mode` trong [resources/ds/pgie_config_yolo26.txt](resources/ds/pgie_config_yolo26.txt):
   > `end2end=False` → giữ **`cluster-mode=2`** | `end2end=True` → đổi sang **`cluster-mode=4`**.

3. **Biên dịch thư viện parser YOLO C++/CUDA** (chạy 1 lần cho mỗi image):
   ```bash
   docker compose run --rm --no-deps --entrypoint "" crowd-ds-g1 \
     make -C resources/ds/nvdsinfer_custom_impl_Yolo CUDA_VER=12.8 clean all
   ```
4. **Cấu hình `.env` & Khởi chạy:**
   Tạo `.env` từ [.env.example](.env.example) (điền `ZONE_ID`, `ORG_ID`, `MQTT_*`, `VMS_S3_*`; mặc định `CAMERA_SOURCE=mqtt`, `EVENT_ENABLED=true`), rồi bật service:
   ```bash
   docker compose up -d
   docker compose logs -f crowd-ds-g1
   ```
   Lần đầu khởi động, DeepStream biên dịch ONNX sang `model_b4_gpu0_fp16.engine` tại thư mục gốc mất khoảng 2–5 phút; từ các lần restart sau sẽ nạp lại trong vài giây.

<details>
<summary>Chạy test offline với file video hoặc RTSP cục bộ (<code>CAMERA_SOURCE=file</code>)</summary>

1. Tạo danh sách camera cục bộ từ mẫu:
   ```bash
   cp resources/configs/cameras.example.yaml resources/configs/cameras.yaml
   # Sửa cameras.yaml trỏ tới link RTSP hoặc file:///project/resources/recordings/test.mp4
   ```
2. Đặt `CAMERA_SOURCE=file` trong `.env` (có thể đặt `EVENT_ENABLED=false` nếu chưa muốn bắn sự kiện lên S3/MQTT thật).
3. Khởi động lại:
   ```bash
   docker compose up -d
   docker compose logs -f crowd-ds-g1
   ```

</details>

---

## 3. Vận hành thường ngày

### Lệnh thường dùng

| Mục đích | Lệnh |
|---|---|
| Kiểm tra trạng thái container | `docker compose ps` |
| Xem log realtime (`Ctrl+C` để thoát) | `docker compose logs -f --tail=100 crowd-ds-g1` |
| Nạp lại code `.py` hoặc file `.yaml` vừa sửa | `docker compose restart crowd-ds-g1` |
| Áp dụng thay đổi trong `.env` / `docker-compose.yml` | `docker compose up -d` |
| Dừng và gỡ container | `docker compose down` |
| Theo dõi FPS từng camera (mỗi 30s) | `python3 tools/check_fps.py --interval 30` |
| Chạy watchdog tự restart khi pipeline treo | `python3 tools/check_service.py` |
| Kiểm tra tải & VRAM GPU | `nvidia-smi` |

### Thay model `.pt` mới

1. Chép `model_moi.pt` vào `resources/ds/models/` (hoặc `resources/runs/train/weights/`).
2. Export ONNX và kiểm tra `[HINT]` (`cluster-mode=2` nếu `end2end=False`, `cluster-mode=4` nếu `end2end=True`):
   ```bash
   tools/export_yolo26.sh model_moi 1280
   ```
3. Mở [resources/ds/pgie_config_yolo26.txt](resources/ds/pgie_config_yolo26.txt), sửa `onnx-file=models/model_moi.onnx` (và `cluster-mode` nếu khác model cũ).
4. **Xóa file `.engine` cũ** để tránh DeepStream nạp lại model cũ:
   ```bash
   rm -f model_b*_gpu*.engine
   ```
5. Khởi động lại container để build engine mới 1 lần rồi cache tại thư mục gốc:
   ```bash
   docker compose restart crowd-ds-g1
   ```

### Vị trí lưu log

- **Log hệ thống & `Pipeline perf`:** `logs/app.log` (xoay vòng 5 MB × 3 file, tự che mật khẩu RTSP).
- **Lịch sử sự kiện đám đông:** `logs/event_logs/<ngày>.log` (trạng thái `OK` + `object_key` S3 hoặc `FAIL`).
- **Payload sự kiện lỗi & nhật ký camera VMS:** `logs/event-error-payloads/<ngày>/` (throttle 1 file/60s/lỗi/cam) và `logs/mqtt_logs/<ngày>.log`.

---

## 4. Cấu trúc thư mục

```text
crowded_detection/
├── main.py                         # Điểm khởi chạy QCoreApplication + MainController
├── Dockerfile                      # Kế thừa huyquang/deepstream-app:8.0 + cài gói Smart VMS
├── docker-compose.yml              # Khai báo service crowd-ds-g1 (GPU 0) / crowd-ds-g2
├── .env.example                    # Mẫu biến môi trường kết nối Smart VMS & MinIO S3
├── requirements.txt                # Danh sách thư viện Python bổ sung
├── build.sh                        # Đóng gói binary Nuitka bên trong container
├── ruff.toml                       # Cấu hình lint Python
├── sync.sh                         # Script đồng bộ code dự án
├── model_b4_gpu0_fp16.engine       # Cache TensorRT engine tự sinh ở gốc repo (gitignored)
├── README.md                       # Tài liệu tổng quan & vận hành nhanh
├── AI_MODULES_MQTT.md              # Đặc tả giao thức MQTT Smart VMS & MinIO S3
├── docs/
│   └── AUTHOR_GUIDE.md             # Sổ tay kỹ thuật, thuật toán, tinh chỉnh & debug
├── tools/
│   ├── export_yolo26.sh / .py      # Export YOLO26 .pt -> .onnx dynamic + verify
│   ├── check_fps.py                # Ghi logs/camera_fps.log từ docker logs
│   ├── check_service.py            # Watchdog giám sát CPU container & tự restart
│   └── class_filter.py             # Sinh filter-out-class-ids cho model multi-class
├── resources/
│   ├── configs/                    # main.yaml và cameras.example.yaml
│   ├── param_config.yaml           # Nguồn cấu hình duy nhất cho pipeline & thuật toán
│   └── ds/                         # pgie_config_yolo26.txt, tracker yml, C++ Yolo parser, models/
├── main_app/
│   ├── models/                     # Cấu hình (main_config, param_config), CameraConfig, CrowdEvent
│   ├── helpers/                    # LatestFrameSlot, DeepStreamMetrics, ds, log, event_log, utils
│   ├── core/                       # Thuật toán thuần Python: proximity, crowd_persistence, crowd_formatter
│   ├── services/                   # VmsMqttService, CameraManager, S3 storage, camera_source
│   ├── threads/                    # ThreadCrowdWorker (mỗi cam) & ThreadCrowdEvent (upload S3/MQTT)
│   └── controller/                 # MainController, DeepStreamPipeline, CameraController, StreamOutputManager
├── tests/
│   ├── test_crowd_pipeline.py      # Unit & integration tests (cần PyYAML/OpenCV trong container)
│   ├── test_crowd_persistence.py   # Tests độc lập thuật toán CrowdPersistence & formatter
│   └── test_ds_metrics.py          # Tests độc lập DeepStreamMetrics
└── logs/                           # Thư mục log runtime (gitignored)
```
