# Build binary bằng Nuitka (tuỳ chọn)

Dùng khi cần giao bản chạy mà không để lộ source Python cho khách.

## Vì sao build trong container

App phụ thuộc thư viện native của DeepStream (`pyds`, GStreamer, CUDA,
TensorRT). Build `--standalone` lỗi ở bước copy `pyds.so` (Nuitka không sửa
được RPATH: `failed to update rpath for '.../pyds.so'`). Cách chạy được:

- Build **bên trong** container DeepStream.
- Chỉ compile code của mình (`--nofollow-imports --include-package=main_app`).
- Thư viện native lấy từ image lúc chạy → binary chỉ chạy được trong đúng image đó.

## Cách làm

```bash
./build.sh
```

Script sẽ: bật service `crowd-ds-g1` → cài `nuitka`, `patchelf` trong
container → build ra `build/main.bin` → copy `resources/` →
sinh `build/docker-compose.binary.yml`.

Chạy thử binary:

```bash
docker exec crowd-ds-g1 bash -lc 'cd build && timeout 15s ./main.bin'
```

Dấu hiệu chạy đúng: in danh sách camera (hoặc kết nối MQTT VMS), tạo pipeline,
tracker khởi tạo, TensorRT engine load.

Chạy bằng compose:

```bash
cd build && docker compose -f docker-compose.binary.yml up -d
```

## Lưu ý

- Engine TensorRT (`resources/ds/models/*.engine`) gắn với GPU + phiên bản
  TensorRT: đổi máy thì để DeepStream build lại.
- `build/` đã nằm trong `.gitignore`.
