#!/usr/bin/env python3
"""Export YOLO26 / YOLO (Ultralytics 8.x) sang ONNX chuẩn DeepStream-Yolo (NvDsInferParseYolo).

Khắc phục lỗi `KeyError: 'feats'` trong Ultralytics 8.4.x khi script export cũ
thay đổi `end2end` sau `fuse()` hoặc lệch trạng thái nhánh `one2many`/`one2one`.

Đầu ra ONNX:
  - input  : "input"  shape [batch, 3, H, W]
  - output : "output" shape [batch, N, 6] = [x1, y1, x2, y2, score, class_id]
"""
from __future__ import annotations

import argparse
import copy
import inspect
import os
import sys
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn


class DeepStreamOutput(nn.Module):
    """Chuẩn hoá tensor đầu ra của Ultralytics Detect sang [B, N, 6] cho NvDsInferParseYolo."""

    def __init__(self, is_end2end: bool, boxes_already_xyxy: bool = False) -> None:
        super().__init__()
        self.is_end2end = is_end2end
        self.boxes_already_xyxy = boxes_already_xyxy

    def forward(self, x):
        if isinstance(x, (tuple, list)):
            x = x[0]

        if self.is_end2end:
            # Ultralytics end2end=True trả sẵn [B, max_det, 6]: [x1, y1, x2, y2, score, class_id]
            return x

        # Ultralytics end2end=False trả [B, 4 + nc, num_anchors] -> chuyển sang [B, num_anchors, 4 + nc]
        x = x.permute(0, 2, 1)
        boxes = x[:, :, :4]
        if not self.boxes_already_xyxy:
            convert_matrix = torch.tensor(
                [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [-0.5, 0.0, 0.5, 0.0], [0.0, -0.5, 0.0, 0.5]],
                dtype=boxes.dtype,
                device=boxes.device,
            )
            boxes = boxes @ convert_matrix
        scores, labels = torch.max(x[:, :, 4:], dim=-1, keepdim=True)
        return torch.cat([boxes, scores, labels.to(boxes.dtype)], dim=-1)


def parse_imgsz(size_args: list[int]) -> Tuple[int, int]:
    if len(size_args) == 1:
        return int(size_args[0]), int(size_args[0])
    if len(size_args) == 2:
        return int(size_args[0]), int(size_args[1])
    raise ValueError(f"--size chỉ nhận 1 hoặc 2 số nguyên (H [W]), nhận được: {size_args}")


def _resolve_head_mode(head: nn.Module, requested_end2end: bool | None) -> bool:
    """Xác định và đồng bộ mode end2end TRƯỚC khi fuse() để tránh forward_head() trả dict rỗng."""
    has_one2many = getattr(head, "cv2", None) is not None and getattr(head, "cv3", None) is not None
    has_one2one = getattr(head, "one2one_cv2", None) is not None and getattr(head, "one2one_cv3", None) is not None

    if not has_one2many and not has_one2one:
        raise RuntimeError("Detect head không còn nhánh cv2 hoặc one2one_cv2 hợp lệ.")

    if requested_end2end is None:
        resolved = bool(getattr(head, "end2end", False))
    else:
        resolved = bool(requested_end2end)

    if resolved and not has_one2one:
        print("[WARN] Checkpoint không có nhánh one2one, tự động chuyển sang end2end=False.")
        resolved = False
    if not resolved and not has_one2many:
        print("[WARN] Checkpoint đã fuse chỉ còn nhánh one2one, tự động giữ end2end=True.")
        resolved = True

    if hasattr(head, "end2end"):
        head.end2end = resolved
    return resolved


def build_deepstream_export_model(
    raw_model: nn.Module,
    imgsz: Tuple[int, int],
    dynamic: bool = True,
    requested_end2end: bool | None = None,
) -> tuple[nn.Module, bool, int, object]:
    """Chuẩn bị model Ultralytics đã fuse + DeepStreamOutput wrapper, an toàn cho 8.4.x."""
    from ultralytics.nn.modules import Detect

    model = copy.deepcopy(raw_model).cpu().float().eval()
    for p in model.parameters():
        p.requires_grad = False

    head = model.model[-1] if hasattr(model, "model") else model
    is_end2end = False
    boxes_already_xyxy = False
    if isinstance(head, Detect):
        is_end2end = _resolve_head_mode(head, requested_end2end)
        boxes_already_xyxy = bool(getattr(head, "xyxy", False))

    if hasattr(model, "fuse"):
        fuse_sig = inspect.signature(model.fuse)
        if "imgsz" in fuse_sig.parameters:
            model = model.fuse(imgsz=list(imgsz))
        else:
            model = model.fuse()

    # Sau fuse(), tuyệt đối KHÔNG đảo lại head.end2end vì nhánh còn lại có thể đã bị xóa
    for m in model.modules():
        if isinstance(m, Detect):
            m.dynamic = dynamic
            m.export = True
            m.format = "onnx"

    names = getattr(model, "names", {})
    nc = getattr(model, "nc", None)
    if nc is None and isinstance(names, dict) and names:
        nc = len(names)
    elif nc is None and isinstance(head, Detect):
        nc = head.nc
    nc = int(nc or 1)

    wrapped = nn.Sequential(
        model,
        DeepStreamOutput(is_end2end=is_end2end, boxes_already_xyxy=boxes_already_xyxy),
    ).eval()
    return wrapped, is_end2end, nc, names


def export_onnx(
    weights: str,
    output: str,
    imgsz: Tuple[int, int],
    batch: int = 1,
    dynamic: bool = True,
    simplify: bool = True,
    opset: int = 17,
    requested_end2end: bool | None = None,
) -> Path:
    import onnx
    from ultralytics import YOLO

    yolo = YOLO(weights)
    wrapped, is_end2end, nc, names = build_deepstream_export_model(
        yolo.model,
        imgsz=imgsz,
        dynamic=dynamic,
        requested_end2end=requested_end2end,
    )

    train_args = getattr(yolo, "ckpt", {}).get("train_args", {}) if isinstance(getattr(yolo, "ckpt", None), dict) else {}
    print(
        f"[INFO] Model metadata: nc={nc}, names={names}, end2end={is_end2end}, "
        f"train_imgsz={train_args.get('imgsz')}, export_imgsz={list(imgsz)}"
    )
    if is_end2end:
        print("[HINT] end2end=True (NMS-free) -> hãy đặt cluster-mode=4 trong resources/ds/pgie_config_yolo26.txt")
    else:
        print("[HINT] end2end=False (cần NMS ngoài) -> hãy đặt cluster-mode=2 trong resources/ds/pgie_config_yolo26.txt")

    dummy_input = torch.zeros(batch, 3, imgsz[0], imgsz[1], dtype=torch.float32)
    with torch.no_grad():
        test_out = wrapped(dummy_input)
    if test_out.ndim != 3 or test_out.shape[-1] != 6:
        raise RuntimeError(f"Output shape không hợp lệ cho NvDsInferParseYolo: {tuple(test_out.shape)}")
    print(f"[INFO] Verified PyTorch forward output shape: {tuple(test_out.shape)}")

    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    export_kwargs = {
        "verbose": False,
        "opset_version": opset,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["output"],
        "dynamic_axes": {"input": {0: "batch"}, "output": {0: "batch"}} if dynamic else None,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(wrapped, dummy_input, str(out_path), **export_kwargs)

    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)

    if simplify:
        try:
            import onnxslim

            onnx_model = onnxslim.slim(onnx_model)
            onnx.save(onnx_model, str(out_path))
            onnx.checker.check_model(onnx_model)
            print("[INFO] Simplified ONNX with onnxslim.")
        except ImportError:
            print("[WARN] onnxslim chưa được cài, bỏ qua bước simplify.")

    try:
        import onnxruntime as ort
        import numpy as np

        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        for test_b in ([1, 2] if dynamic else [batch]):
            arr = np.zeros((test_b, 3, imgsz[0], imgsz[1]), dtype=np.float32)
            out_ort = sess.run(["output"], {"input": arr})[0]
            assert out_ort.ndim == 3 and out_ort.shape[0] == test_b and out_ort.shape[2] == 6
            print(f"[INFO] ONNXRuntime verified batch={test_b} -> output shape={out_ort.shape}")
    except ImportError:
        print("[WARN] onnxruntime chưa được cài, bỏ qua bước verify inference.")

    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLO26 sang ONNX chuẩn DeepStream-Yolo")
    parser.add_argument("-w", "--weights", required=True, help="Đường dẫn tới file .pt")
    parser.add_argument("-o", "--output", default="", help="Đường dẫn file .onnx đầu ra")
    parser.add_argument("-s", "--size", nargs="+", type=int, default=[1280], help="Kích thước ảnh: 1280 hoặc 1280 1280")
    parser.add_argument("--batch", type=int, default=1, help="Batch size dùng khi trace ONNX (mặc định 1)")
    parser.add_argument("--dynamic", action="store_true", help="Bật dynamic batch axis")
    parser.add_argument("--simplify", action="store_true", help="Tối ưu ONNX bằng onnxslim")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (mặc định 17)")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--end2end", dest="end2end", action="store_true", help="Ép xuất nhánh end2end (NMS-free)")
    mode_group.add_argument("--no-end2end", dest="end2end", action="store_false", help="Ép xuất nhánh one2many (cần NMS)")
    parser.set_defaults(end2end=None)

    args = parser.parse_args()
    if args.dynamic and args.batch != 1:
        args.batch = 1

    weights_path = Path(args.weights)
    if not weights_path.is_file():
        sys.exit(f"Không tìm thấy file weights: {weights_path}")

    out_file = args.output or str(weights_path.with_suffix(".onnx"))
    imgsz = parse_imgsz(args.size)

    # Tránh lỗi ghi settings Ultralytics ở thư mục read-only nếu chạy trong sandbox/CI
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path.home() / ".config"))

    out_path = export_onnx(
        weights=str(weights_path),
        output=out_file,
        imgsz=imgsz,
        batch=args.batch,
        dynamic=args.dynamic,
        simplify=args.simplify,
        opset=args.opset,
        requested_end2end=args.end2end,
    )
    print(f"[DONE] Exported ONNX -> {out_path}")


if __name__ == "__main__":
    main()
