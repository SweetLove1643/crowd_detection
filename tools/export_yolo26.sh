#!/usr/bin/env bash
# Export YOLO26 (.pt tự train hoặc Ultralytics pretrained) -> ONNX theo định dạng DeepStream-Yolo.
#
#   tools/export_yolo26.sh [24_nov|final2|path/to/model.pt|yolo26s] [imgsz]
#
# Ví dụ:
#   tools/export_yolo26.sh 24_nov 1280
#   tools/export_yolo26.sh resources/runs/train/weights/final2.pt 1280
#
# Kết quả: resources/ds/models/<model>.onnx  (batch động / --dynamic)
# Engine TensorRT KHÔNG build ở đây: DeepStream tự build lần chạy đầu tiên
# (trên đúng GPU RTX A400 + đúng phiên bản TensorRT của container).
set -euo pipefail

MODEL_ARG="${1:-24_nov}"
IMGSZ="${2:-1280}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK_DIR="${WORK_DIR:-$ROOT/build/yolo26-export}"
OUT_DIR="$ROOT/resources/ds/models"
EXPORTER="$ROOT/tools/export_yolo26.py"
PYTHON="${PYTHON:-python3}"
ULTRA_ASSETS="${ULTRA_ASSETS:-https://github.com/ultralytics/assets/releases/download/v8.4.0}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cpu}"
TORCH_SPEC="${TORCH_SPEC:-torch>=2.4,<2.9}"

resolve_pt() {
  local arg="$1"
  if [[ -f "$arg" ]]; then
    cd "$(dirname "$arg")" && pwd | xargs -I{} echo "{}/$(basename "$arg")"
    return 0
  fi
  if [[ -f "$ROOT/$arg" ]]; then
    echo "$ROOT/$arg"
    return 0
  fi
  local base="${arg%.pt}"
  for candidate in \
    "$ROOT/resources/runs/train/weights/$base.pt" \
    "$ROOT/resources/ds/models/$base.pt" \
    "$WORK_DIR/$base.pt"; do
    if [[ -f "$candidate" ]]; then
      echo "$candidate"
      return 0
    fi
  done
  return 1
}

mkdir -p "$WORK_DIR" "$OUT_DIR"
PT_SOURCE=""
if PT_SOURCE="$(resolve_pt "$MODEL_ARG")"; then
  MODEL_NAME="$(basename "$PT_SOURCE" .pt)"
else
  MODEL_NAME="${MODEL_ARG%.pt}"
fi

cd "$WORK_DIR"

echo "[1/4] Tạo venv ($PYTHON) trong $WORK_DIR/.venv"
[ -d .venv ] || "$PYTHON" -m venv .venv
# shellcheck disable=SC1091
. .venv/bin/activate
python -m pip install -q --upgrade pip

echo "[2/4] Cài ultralytics + onnx"
if [ "$(uname -s)" = "Linux" ]; then
  python -m pip install -q "$TORCH_SPEC" torchvision --index-url "$TORCH_INDEX"
else
  python -m pip install -q "$TORCH_SPEC" torchvision
fi
python -m pip install -q ultralytics onnx onnxslim onnxruntime

echo "[3/4] Chuẩn bị weight $MODEL_NAME.pt"
if [[ -n "$PT_SOURCE" && -f "$PT_SOURCE" ]]; then
  PT_FILE="$PT_SOURCE"
  echo "Sử dụng weight có sẵn: $PT_FILE"
else
  PT_FILE="$WORK_DIR/$MODEL_NAME.pt"
  echo "Không thấy file local, tải từ $ULTRA_ASSETS/$MODEL_NAME.pt ..."
  curl -fL -o "$PT_FILE" "$ULTRA_ASSETS/$MODEL_NAME.pt"
fi

echo "[4/4] Export ONNX (imgsz=$IMGSZ, dynamic batch) bằng tools/export_yolo26.py"
python "$EXPORTER" -w "$PT_FILE" -o "$OUT_DIR/$MODEL_NAME.onnx" -s "$IMGSZ" --dynamic --simplify

echo
echo "Xong: $OUT_DIR/$MODEL_NAME.onnx"
echo "Kiểm tra resources/ds/pgie_config_yolo26.txt:"
echo "  - onnx-file=models/$MODEL_NAME.onnx"
echo "  - model-engine-file=../../model_b4_gpu0_fp16.engine  (NvDsInferYoloCudaEngineGet ghi file ở /project)"
echo "  - Đối chiếu gợi ý cluster-mode (2 hoặc 4) được in ở bước [4/4]."
