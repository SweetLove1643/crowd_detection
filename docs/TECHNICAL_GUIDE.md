# Hướng dẫn Kỹ thuật & Thuật toán — Crowd Detection (DeepStream 8.0)

Tài liệu này tổng hợp kiến trúc nội bộ, giải thuật phân cụm & xác thực đám đông, cách đọc log hiệu năng và bí quyết tinh chỉnh độ trễ / VRAM trên **NVIDIA DeepStream 8.0**. Giao thức tích hợp Smart VMS (MQTT + MinIO S3) được tách riêng tại [AI_MODULES_MQTT.md](../AI_MODULES_MQTT.md).

---

## Mục lục

1. [Kiến trúc & Luồng dữ liệu độ trễ thấp](#1-kiến-trúc--luồng-dữ-liệu-độ-trễ-thấp)
2. [Thuật toán Phân cụm Phối cảnh 2.5D (`ProximityEvaluator`)](#2-thuật-toán-phân-cụm-phối-cảnh-25d-proximityevaluator)
3. [Thuật toán Xác thực Đám đông (`CrowdPersistence`)](#3-thuật-toán-xác-thực-đám-đông-crowdpersistence)
4. [Đọc & Chẩn đoán Log `Pipeline perf`](#4-đọc--chẩn-đoán-log-pipeline-perf)
5. [Bảng tinh chỉnh nhanh theo tình huống thực tế](#5-bảng-tinh-chỉnh-nhanh-theo-tình-huống-thực-tế)
6. [Hướng dẫn mở rộng (ROI Polygon & Multi-GPU)](#6-hướng-dẫn-mở-rộng-roi-polygon--multi-gpu)
7. [Bài học kỹ thuật & Quyết định thiết kế](#7-bài-học-kỹ-thuật--quyết-định-thiết-kế)

---

## 1. Kiến trúc & Luồng dữ liệu độ trễ thấp

```mermaid
flowchart LR
    RTSP["Camera RTSP (15 FPS)"] --> BIN["nvurisrcbin\n(TCP RTP, latency=100ms, drop-on-latency=true)"]
    BIN --> MUX["nvstreammux\n(1280x720, batch=4, attach-sys-ts=true)"]
    MUX --> Q1["queue-pgie\n(max=1, leaky=2)"]
    Q1 --> PGIE["nvinfer YOLO26\n(TensorRT FP16)"]
    PGIE --> TRK["nvtracker\n(NvDCF / IOU)"]
    TRK --> Q2["queue-main\n(max=1, leaky=2)"]
    Q2 --> CONV["nvvideoconvert -> RGBA"]
    CONV --> PROBE["Pad Probe\n(Smart Frame Copy + captured_at)"]
    PROBE -- "LatestFrameSlot\n(put ghi de, get frame tuoi)" --> CW["ThreadCrowdWorker\n(1 thread / camera)"]
    CW -- "QoS 0 <=10Hz" --> BBOX["smart_vms/ai/bbox/{code}"]
    CW -- "sig_crowd" --> EV["ThreadCrowdEvent\n(MinIO S3 + MQTT QoS 1)"]
```

### Ba nguyên tắc chống trễ BBox trên Smart VMS
1. **Không tích trữ buffer RTSP (`rtsp_latency_ms: 100`, `drop_on_latency: true`)**:
   Mặc định GStreamer `rtspsrc` đặt `rtpjitterbuffer latency=2000ms`. Khi mạng hoặc MediaMTX khựng nhẹ, GStreamer giữ lại tới 2 giây frame cũ rồi xả dồn (`burst > 15 FPS`), làm khung BBox vẽ lên Web VMS bị chậm pha. `ds_controller.py` ép trực tiếp `latency` xuống `100ms` và `drop-on-latency=true` qua cả thuộc tính `nvurisrcbin` lẫn signal `deep-element-added` xuống các element con (`rtspsrc` / `rtpjitterbuffer`).
2. **Hàng đợi xả frame cũ (`queue-pgie`, `queue-main` với `max-size-buffers=1, leaky=2`)**:
   Nếu GPU xử lý chậm hơn nhịp camera trong khoảnh khắc ngắn, queue `leaky=2` (downstream) tự hủy batch cũ nhất để `nvinfer` luôn suy luận trên batch mới nhất.
3. **`LatestFrameSlot` + `max_frame_age_seconds: 0.40`**:
   Thay vì `queue.Queue` FIFO (dễ giữ lại frame cũ trong burst), `LatestFrameSlot` ([main_app/helpers/frame_slot.py](../main_app/helpers/frame_slot.py)) luôn ghi đè `_latest` mỗi lần probe đẩy vào và hủy những payload tồn đọng quá `0.40s` trước khi chạy phân cụm & gửi BBox.

---

## 2. Thuật toán Phân cụm Phối cảnh 2.5D (`ProximityEvaluator`)

Cài đặt tại [main_app/core/proximity.py](../main_app/core/proximity.py). Mục tiêu: gom những người đứng gần nhau trên mặt sàn thành các cụm dù camera nhìn xiên.

### Bước 1 — Biểu diễn hình học từng người
Với bbox $(x_1, y_1, x_2, y_2)$ và chiều rộng/cao $w_i = x_2 - x_1$, $h_i = y_2 - y_1$:
- Tâm bbox (hoặc vị trí đại diện): $c_{x,i} = \frac{x_1 + x_2}{2}$, $c_{y,i} = \frac{y_1 + y_2}{2}$.
- Kích thước đặc trưng $L_i$ (tham số `proximity.length_mode` trong [resources/param_config.yaml](../resources/param_config.yaml)):
  - `max` *(mặc định)*: $L_i = \max(w_i, h_i)$ — ổn định khi người ngồi hoặc cúi.
  - `height`: $L_i = h_i$ — phù hợp cảnh toàn người đứng thẳng.

### Bước 2 — Khoảng cách hiệu chỉnh phối cảnh trục Y (`y_scale`)
Camera CCTV gắn cao chiếu xuống làm khoảng cách theo chiều sâu (trục dọc $Y$) bị nén mạnh hơn chiều ngang ($X$). Khoảng cách hiệu dụng giữa hai người $(i, j)$ được kéo giãn theo trục $Y$:

$$D(i, j) = \sqrt{(c_{x,i} - c_{x,j})^2 + \left((c_{y,i} - c_{y,j}) \times \text{y\_scale}\right)^2}$$

### Bước 3 — Kết nối cạnh & Tìm thành phần liên thông
Hai người $(i, j)$ được coi là đứng gần nhau khi:

$$D(i, j) < \alpha \times \frac{L_i + L_j}{2}$$

Đồ thị vô hướng được tách thành các cụm bằng duyệt liên thông. Cụm có số người $\ge \text{crowd.min\_persons}$ (mặc định `5`) trở thành cụm ứng viên đám đông.

---

## 3. Thuật toán Xác thực Đám đông (`CrowdPersistence`)

Cài đặt tại [main_app/core/crowd_persistence.py](../main_app/core/crowd_persistence.py) — lọc nhiễu nhất thời (người đi lướt qua nhau) và giữ ổn định khung đỏ khi có người ở rìa bước ra/vào.

```mermaid
stateDiagram-v2
    [*] --> BinhThuong
    BinhThuong --> UngVienMoi: "Cum >= min_persons"
    UngVienMoi --> TichLuy: "Khop Track ID / History ID / IoU"
    TichLuy --> TichLuy: "Mat dau tam thoi < grace_s"
    TichLuy --> CanhBao: "Ton tai >= persistence_seconds"
    CanhBao --> DaGui: "Upload S3 + Publish MQTT OK"
    DaGui --> CanhBao: "Lap lai sau event_repeat_interval_seconds"
    TichLuy --> BinhThuong: "Giai tan > grace_s"
    DaGui --> BinhThuong: "Giai tan > grace_s"
```

### Cơ chế cốt lõi
1. **Đối sánh ứng viên 3 tầng (`score`)**:
   - Trùng `track_id` hiện tại (`overlap * 10.0`)
   - Trùng lịch sử `track_id` từng thuộc cụm (`hist_overlap * 3.0`)
   - Trùng không gian (`iou * 5.0 + (1.0 - center_ratio)` khi `iou >= spatial_iou_threshold` hoặc khoảng cách tâm $\le$ `center_distance_ratio * diag`)
   Nhờ vậy dù `nvtracker` bị đổi ID khi che khuất, đồng hồ persistence `30s` vẫn tiếp tục chạy đúng cụm đó.
2. **Ân hạn thích ứng (Adaptive Grace Period)**:
   $$\text{effective\_grace} = \max(\text{track\_grace\_seconds},\ \text{frame\_interval\_s} \times 2.5)$$
   Giúp cụm không bị reset khi bị hụt detect 1–3 frame liên tiếp.
3. **Hold-only bbox đỏ (`bbox.hold_seconds: 3.0`) + Làm mượt EMA (`bbox.smoothing_alpha: 0.35`) + Hấp thụ cụm gộp**:
   - Khi 1 người ở rìa tạm tách ra khiến cụm tụt xuống còn `min_persons - 1`, cụm lõi vẫn giữ bbox đỏ tối đa `hold_seconds` để Web VMS không nhấp nháy xanh/đỏ.
   - Bốn cạnh bbox đỏ được làm mượt EMA $\text{prev} \times (1 - \alpha) + \text{new} \times \alpha$, đồng thời hấp thụ cụm con nếu 2 đám đông tiến sát nhập làm một.
4. **Hàng đợi gửi sự kiện (`ThreadCrowdEvent`)**:
   - Upload JPEG lên MinIO S3 (pool 4 thread), chỉ publish MQTT QoS 1 sau khi S3 trả về `200 OK`.
   - Nếu S3 hoặc MQTT lỗi: gọi `complete_publish(track_ids, False)` để thử lại sau `event_retry_delay_seconds` (`5s`), đồng thời throttle lưu JSON lỗi vào `logs/event-error-payloads/` (tối đa 1 file / 60s / loại lỗi / camera) tránh tràn đĩa.

---

## 4. Đọc & Chẩn đoán Log `Pipeline perf`

Mỗi 5 giây (`debug.performance_log_interval_seconds`), `ThreadCrowdWorker` ghi 1 dòng tổng hợp cả **DeepStream GPU Pipeline** (`ds=[...]`, điều khiển bởi `debug.ds_metrics_enabled: true`) và **Python Worker** (`py=[...]`) vào [logs/app.log](../logs/app.log):

```text
Pipeline perf camera=san-cot-co frames=74 fps=14.80 src_fps=14.80 dec_fps=14.80 ds_drop=0/0 slot_drop=0/0 age=0.2/0.5ms bbox_ok=37/37 ds=[read_gap=67.5/92.0ms decode=2.4/5.1ms mux=18.2/34.0ms q_pgie=0.3/1.1ms infer=6.8/11.2ms track=2.1/4.3ms conv=0.6/1.2ms copy=0.0/1.8ms ds_total=30.4/45.0ms] py=[cluster=0.2/0.4ms crowd=0.0/0.1ms bbox_build=0.1/0.1ms bbox_publish=0.1/0.2ms annotate=0.0/0.0ms snapshot_encode=0.0/0.0ms loop=0.4/1.0ms]
```

### Ý nghĩa từng chỉ số tổng quan

| Trường | Ý nghĩa | Ngưỡng tốt |
|---|---|---|
| `frames` / `fps` | Số frame `ThreadCrowdWorker` xử lý xong trong ~5 giây và FPS đầu ra | Khớp với `src_fps` của camera, không vọt vượt FPS thật |
| `src_fps` | Tần suất frame thô thực tế từ RTSP đi vào bộ giải mã (`nvdecoder` sink pad) | Bằng đúng FPS camera đang phát (vd `~14.8` hoặc `~10.0` nếu camera bật VFR/Smart Codec) |
| `dec_fps` | Tần suất frame ra khỏi bộ giải mã đi vào `nvstreammux` | Phải bằng `src_fps`; nếu `dec_fps < src_fps` → rớt gói/lỗi decode |
| `ds_drop=P/M` | `P`: frame rớt tại `queue-pgie` (trước `nvinfer`); `M`: frame rớt sau `nvinfer` (tại `queue-main` hoặc `nvtracker`) | `0/0`; nếu `P > 0` nghĩa là GPU inference đang chậm hơn tốc độ camera |
| `slot_drop=A/B` | `A`: frame cũ bị ghi đè trong `LatestFrameSlot` do Python bận; `B`: frame bị hủy do quá tuổi (`max_frame_age_seconds`) | `0/0` |
| `age=avg/max` | Độ trễ từ lúc DeepStream probe nhận buffer tới lúc Python bắt đầu xử lý | `avg < 20ms`, `max < 150ms` |
| `bbox_ok=X/Y` | Số lần gửi MQTT BBox QoS 0 thành công / tổng lần cần gửi (giới hạn `10Hz`) | `X == Y` |

### Ý nghĩa chi tiết `ds=[avg/max ms]` và `py=[avg/max ms]`

| Công đoạn | Thành phần đo | Bình thường (RTX A400) | Khi nghẽn cần lưu ý |
|---|---|---|---|
| `ds.read_gap` | Khoảng cách thời gian giữa 2 frame RTSP liên tiếp vào decoder (`≈ 1000 / src_fps`) | `~67ms` (15 FPS) / `~100ms` (10 FPS) | Vọt `> 300ms` → mạng chập chờn hoặc camera hạ FPS |
| `ds.decode` | Thời gian `nvv4l2decoder` giải mã 1 frame trên NVDEC | `1–6ms` | `> 25ms` → quá nhiều luồng decode/H.265 nặng |
| `ds.mux` | Thời gian chờ gom batch tại `nvstreammux` (`batched-push-timeout`) | `0–35ms` | Cao tới `batched-push-timeout` khi 1 camera chậm nhịp kéo chờ |
| `ds.q_pgie` | Thời gian frame chờ trong `queue-pgie` trước `nvinfer` | `< 2ms` | `> 10ms` + `P > 0` → `nvinfer` quá tải |
| `ds.infer` | Thời gian TensorRT `nvinfer` chạy YOLO26 cho cả batch | `5–18ms` | Tăng mạnh → giảm `interval=1` hoặc hạ batch |
| `ds.track` | Thời gian `nvtracker` (NvDCF / IOU) theo dõi đối tượng | `1–8ms` | Cao khi quá đông người → đổi sang `config_tracker_IOU.yml` |
| `ds.conv` | Thời gian qua `queue-main` + `nvvideoconvert` sang RGBA | `< 2ms` | Cao nếu đang ghi video debug hoặc copy nhiều frame |
| `ds.copy` | Thời gian `NvBufSurface -> NumPy` CPU (chỉ tốn khi `needs_frame=True` hoặc `>= min_persons`) | `0.0ms` (lúc bình thường) | Luôn `0ms` khi ít người |
| `ds.ds_total` | Tổng độ trễ từ lúc vào (hoặc ra) decoder tới xong RGBA probe | `< 45ms` | Tổng phản ánh sức khỏe toàn pipeline C++/GPU |
| `py=[...]` | Thời gian Python: `cluster`, `crowd`, `bbox_build`, `bbox_publish`, `annotate`, `snapshot_encode`, `loop` | `loop_avg < 2ms` | Cao nếu bật `debug.video_enabled: true` hoặc broker MQTT lag |

### Bảng chẩn đoán nhanh nguyên nhân tụt FPS

| Dấu hiệu trong log | Kết luận chính xác | Hướng xử lý |
|---|---|---|
| `src_fps ≈ 10.0`, `dec_fps ≈ 10.0`, `ds_drop=0/0`, `ds_total < 45ms` | **Không phải lỗi DeepStream** — chính camera / luồng RTSP đang chỉ gửi 10 FPS (thường do camera bật VFR / Smart Codec / H.265+ khi cảnh tĩnh hoặc mạng giảm bitrate) | Kiểm tra bằng `ffprobe`, tắt Smart Codec/VFR trên camera để ép CBR 15 FPS nếu cần |
| `src_fps ≈ 15.0`, `dec_fps < 13.0` hoặc `ds.decode > 25ms` | Nghẽn ở khâu đọc mạng RTSP hoặc phần cứng NVDEC decode | Kiểm tra mạng LAN/MediaMTX, giảm số camera độ phân giải quá cao trên 1 GPU |
| `dec_fps ≈ 15.0`, `ds.infer` cao, `ds_drop P > 0` | GPU TensorRT (`nvinfer`) không theo kịp batch | Đặt `interval=1` trong `pgie_config_yolo26.txt` hoặc chia bớt camera sang container/GPU khác |
| `ds.track` cao (> 15ms) | Tracker NvDCF tốn tải khi cảnh quá đông người | Đổi `tracker.ll_config_file` sang [config_tracker_IOU.yml](../resources/ds/config_tracker_IOU.yml) |
| `ds_drop=0/0`, `slot_drop A > 0`, `py.loop` cao | Tầng Python (`ThreadCrowdWorker`) xử lý chậm hơn GPU | Tắt `debug.video_enabled`, kiểm tra broker MQTT |

**Các dòng log hữu ích khác:**
- `logs/camera_fps.log` (do `tools/check_fps.py` ghi): theo dõi FPS 10s theo từng camera.
- `logs/event_logs/<ngày>.log`: lịch sử sự kiện `OK` kèm `object_key` hoặc `FAIL` kèm mã lỗi S3/MQTT chi tiết.
- `logs/mqtt_logs/<ngày>.log`: mọi payload camera VMS đẩy xuống.

---

## 5. Bảng tinh chỉnh nhanh theo tình huống thực tế

File chỉnh duy nhất cho thuật toán & pipeline: [resources/param_config.yaml](../resources/param_config.yaml) và [resources/ds/pgie_config_yolo26.txt](../resources/ds/pgie_config_yolo26.txt).

| Triệu chứng | Tham số cần chỉnh |
|---|---|
| Camera góc cao thẳng đứng (`top-down`), người ở hơi xa nhau đã gom cụm | Giảm `proximity.y_scale` (`1.2 → 1.0`), giảm `proximity.alpha` (`2.0 → 1.3–1.6`) |
| Camera góc thấp nhìn xiên, người đứng theo hàng dọc khó gom cụm | Tăng `proximity.y_scale` (`1.2 → 1.8–2.0`) |
| 1 người bị detect thành 2 box chồng nhau (gây đếm dư người) | Hạ `nms-iou-threshold` trong [pgie_config_yolo26.txt](../resources/ds/pgie_config_yolo26.txt) (`0.55 → 0.45`) |
| Sót người đứng xa / tối màu | Giảm `model.min_confidence` (`0.7 → 0.55–0.6`) trong `param_config.yaml` |
| Khung đỏ nhấp nháy khi người ở rìa ra vào | Tăng `bbox.hold_seconds` (`3.0 → 4.0`) hoặc giảm `bbox.smoothing_alpha` (`0.35 → 0.25`) |
| BBox trên Web VMS vẫn bị trễ pha sau camera RTSP | Giảm `reconnect.rtsp_latency_ms` (`100 → 50`), giảm `bbox.max_frame_age_seconds` (`0.40 → 0.25`), hoặc bật `reconnect.low_latency_mode: true` nếu luồng không dùng B-frame |
| Hết VRAM trên RTX A400 4GB khi chạy nhiều camera | Đặt `interval=1` trong `pgie_config_yolo26.txt`, đổi `ll_config_file` sang [config_tracker_IOU.yml](../resources/ds/config_tracker_IOU.yml), giảm `MAX_BATCH_SIZE` hoặc tách `CAMERA_CODES` sang container khác |

---

## 6. Hướng dẫn mở rộng (ROI Polygon & Multi-GPU)

1. **Giới hạn vùng phát hiện (Polygon ROI)**:
   - Chế độ `CAMERA_SOURCE=file`: điền trực tiếp trường `roi: [[x, y], ...]` (tọa độ pixel `1280×720`) trong `resources/configs/cameras.yaml`. `ThreadCrowdWorker._filter_detections()` đã tích hợp sẵn `foot_point_in_polygon(bbox, roi)` kiểm tra điểm giữa cạnh dưới bbox (chân).
   - Chế độ `CAMERA_SOURCE=mqtt`: có thể subscribe thêm topic `smart_vms/cameras/+/ai_zones/CROWD_DETECTION` (xem §6.2 trong [AI_MODULES_MQTT.md](../AI_MODULES_MQTT.md)), quy đổi tọa độ chuẩn hóa `0..1` sang pixel `1280×720` và gán vào `camera.roi`.
2. **Đổi sang model multi-class**:
   - Dùng [tools/class_filter.py](../tools/class_filter.py) để tạo `filter-out-class-ids`, cập nhật `num-detected-classes` trong `pgie_config_yolo26.txt`, `labels.txt` và `model.class_ids` trong `param_config.yaml`.
3. **Chia tải nhiều GPU hoặc nhiều container**:
   - Giữ `CAMERA_SOURCE=mqtt` và gán `CAMERA_CODES=CAM_01,CAM_02,CAM_03,CAM_04` cho container 1 (`crowd-ds-g1`), mở rộng `crowd-ds-g2` trong [docker-compose.yml](../docker-compose.yml) với danh sách camera còn lại và đặt `MQTT_CLIENT_ID` khác nhau giữa các tiến trình nếu chạy khác máy/khác config.

---

## 7. Bài học kỹ thuật & Quyết định thiết kế

1. **`botocore >= 1.36` gây lỗi `403 SignatureDoesNotMatch` với MinIO**:
   Từ `botocore 1.36`, SDK tự bật `request_checksum_calculation="when_supported"` và chèn header checksum vào `PutObject`, khiến MinIO tính sai chữ ký SigV4. Cần ép `request_checksum_calculation="when_required"` và `response_checksum_validation="when_required"` cả trong `botocore.config.Config` ([s3_storage.py](../main_app/services/s3_storage.py)) lẫn `ENV` trong [Dockerfile](../Dockerfile).
2. **`rtspsrc` mặc định buffer 2000ms + FIFO queue gây burst FPS & trễ BBox**:
   Chỉ bật `drop-on-latency=true` mà không hạ `latency` trên element con (`rtspsrc`/`rtpjitterbuffer`) và không đặt `queue(leaky=2)` khiến frame dồn trong RAM/GPU rồi xả ở tốc độ > 15 FPS. Giải pháp kết hợp hạ `rtsp_latency_ms: 100` + `queue leaky=2` + `LatestFrameSlot` + hủy frame quá `0.40s` giúp triệt tiêu độ trễ tích lũy.
3. **Khớp đường dẫn `model-engine-file` của DeepStream-Yolo**:
   Plugin C++ `NvDsInferYoloCudaEngineGet` xuất engine ra `/project/model_b4_gpu0_fp16.engine` tại thư mục làm việc. Trỏ `model-engine-file=../../model_b4_gpu0_fp16.engine` trong [pgie_config_yolo26.txt](../resources/ds/pgie_config_yolo26.txt) giúp container khởi động lại nạp engine ngay (~2 giây) thay vì rebuild 2–5 phút.
4. **Ultralytics YOLO26 8.4.x `KeyError: 'feats'` khi export ONNX**:
   `tools/export_yolo26.py` khóa thuộc tính `end2end` của Detect head **trước** khi gọi `model.fuse()`, ngăn việc bật `end2end` sau `fuse()` khi nhánh `one2one` không còn `feats`.
5. **Không gửi `smart_vms/cameras/getdevice` khi khởi động `CROWD_DETECTION`**:
   `smart_vms/cameras/zone/{ZONE_ID}` đã lưu retained message trên Broker; việc tự publish `getdevice` thiếu ngữ cảnh có thể làm backend ghi đè rỗng `[]` lên retained topic.
6. **File `.env` chứa mật khẩu có dấu `#`**:
   Trong `.env`, giá trị có `#` (như `team1@123#` hay `Atin@123#`) phải viết liền sau `=` không có dấu cách đứng trước `#` để cả `docker compose` lẫn `python-dotenv` đọc nguyên vẹn.
