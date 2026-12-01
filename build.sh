#!/usr/bin/env bash
# Build main.py thành binary bằng Nuitka, chạy TRONG container DeepStream
# (dùng pyds / GStreamer / CUDA có sẵn của image). Chi tiết: docs/build-nuitka.md
#
#   ./build.sh                       # dùng service crowd-ds-g1
#   SERVICE_NAME=crowd-ds-g2 ./build.sh
set -euo pipefail

SERVICE_NAME="${SERVICE_NAME:-crowd-ds-g1}"
CONTAINER_NAME="${CONTAINER_NAME:-$SERVICE_NAME}"
OUTPUT_DIR="${OUTPUT_DIR:-build}"
ENTRYPOINT_FILE="${ENTRYPOINT_FILE:-main.py}"
DS_IMAGE="${DS_IMAGE:-quanphan/deepstream-crowd:8.0}"

if [[ ! -f "$ENTRYPOINT_FILE" ]]; then
  echo "Entrypoint '$ENTRYPOINT_FILE' not found in $(pwd)" >&2
  exit 1
fi

echo "[1/6] Starting service '$SERVICE_NAME'..."
docker compose up -d "$SERVICE_NAME"

echo "[2/6] Waiting for container '$CONTAINER_NAME'..."
until docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null | grep -q true; do
  sleep 1
done

echo "[3/6] Installing Nuitka inside container..."
docker exec "$CONTAINER_NAME" bash -lc "
  python3 -m pip install --break-system-packages -q nuitka ordered-set zstandard &&
  apt-get update -qq && apt-get install -y -qq patchelf
"

echo "[4/6] Building '$ENTRYPOINT_FILE' with Nuitka..."
docker exec "$CONTAINER_NAME" bash -lc "
  rm -rf '$OUTPUT_DIR' &&
  python3 -m nuitka --nofollow-imports --include-package=main_app \
    --include-data-dir=resources=resources --output-dir='$OUTPUT_DIR' '$ENTRYPOINT_FILE'
"

echo "[5/6] Verifying binary..."
docker exec "$CONTAINER_NAME" bash -lc "test -f '$OUTPUT_DIR/main.bin' && file '$OUTPUT_DIR/main.bin'"
cp -r ./resources "$OUTPUT_DIR/"

echo "[6/6] Writing $OUTPUT_DIR/docker-compose.binary.yml ..."
cat > "$OUTPUT_DIR/docker-compose.binary.yml" <<YAML
services:
  crowd-ds-bin-g1:
    image: $DS_IMAGE
    container_name: crowd-ds-bin-g1
    working_dir: /project
    command: ./main.bin
    restart: unless-stopped
    network_mode: host
    env_file:
      - path: ../.env
        required: false
    environment:
      - CAMERA_GROUP=
      - CAMERA_CODES=
    volumes:
      - ./:/project
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              device_ids: ["0"]
              capabilities: [gpu]
YAML

echo "Done. Binary: $OUTPUT_DIR/main.bin"
echo "Smoke test: docker exec $CONTAINER_NAME bash -lc 'cd $OUTPUT_DIR && timeout 15s ./main.bin'"
