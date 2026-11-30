#!/usr/bin/env python3
"""In dòng filter-out-class-ids cho nvinfer, giữ lại các class muốn detect.

    python3 tools/class_filter.py 0          # chỉ person
    python3 tools/class_filter.py person     # theo tên trong labels.txt

Dán kết quả vào resources/ds/pgie_config_yolo26.txt và sửa model.class_ids
trong resources/param_config.yaml cho khớp.
"""
import sys
from pathlib import Path

LABELS = Path(__file__).resolve().parent.parent / "resources" / "ds" / "labels.txt"


def main():
    labels = [line.strip() for line in LABELS.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    keep = set()
    for arg in sys.argv[1:]:
        if arg.isdigit():
            keep.add(int(arg))
        elif arg in labels:
            keep.add(labels.index(arg))
        else:
            sys.exit(f"Không thấy class '{arg}' trong {LABELS}")
    drop = [str(i) for i in range(len(labels)) if i not in keep]
    print("# giữ: " + ", ".join(f"{i}={labels[i]}" for i in sorted(keep)))
    print("filter-out-class-ids=" + ";".join(drop))
    print(f"# param_config.yaml -> model.class_ids: {sorted(keep)}")


if __name__ == "__main__":
    main()
