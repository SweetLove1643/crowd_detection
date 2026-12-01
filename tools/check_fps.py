#!/usr/bin/env python3
"""FPS tracer: đọc log docker của các service GPU, ghi bảng FPS từng camera.

Mỗi ThreadCrowdWorker in 10s/lần:  [FPS] camera=<code> fps=<n>
Script lấy giá trị cuối cùng trong 60s gần nhất của mỗi container GPU trong
docker-compose.yml, đối chiếu với resources/configs/cameras.yaml (nếu có) và ghi
logs/camera_fps.log:

    <camera_code> - fps: N
    fps = -1: camera có trong cameras.yaml nhưng không thấy dòng FPS
             (container chết, camera bị gỡ khỏi pipeline, sai group...).

Chạy trên host (cần docker CLI + PyYAML):
    python3 tools/check_fps.py                 # chạy 1 lần
    python3 tools/check_fps.py --interval 30   # lặp mỗi 30s
"""
import argparse
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import yaml

ROOT = Path(__file__).resolve().parent.parent
COMPOSE_PATH = ROOT / "docker-compose.yml"
CAMERAS_PATH = ROOT / "resources" / "configs" / "cameras.yaml"
OUTPUT_PATH = ROOT / "logs" / "camera_fps.log"

FPS_RE = re.compile(r"camera=(\S+)\s+fps=(-?\d+)")


def log(msg: str, stream=sys.stdout):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", file=stream, flush=True)


def gpu_containers() -> List[str]:
    """Tên container của các service có reserve GPU trong docker-compose.yml."""
    compose = yaml.safe_load(COMPOSE_PATH.read_text(encoding="utf-8"))
    names = []
    for name, svc in (compose.get("services") or {}).items():
        try:
            devices = svc["deploy"]["resources"]["reservations"]["devices"]
        except (KeyError, TypeError):
            continue
        if any("gpu" in (d.get("capabilities") or []) for d in devices):
            names.append(svc.get("container_name") or name)
    return names


def camera_ids() -> List[str]:
    if not CAMERAS_PATH.exists():
        return []
    data = yaml.safe_load(CAMERAS_PATH.read_text(encoding="utf-8")) or {}
    return [str(c.get("code") or c.get("id")) for c in data.get("cameras", []) if (c.get("code") or c.get("id"))]


def container_logs(name: str) -> str:
    try:
        out = subprocess.run(
            ["docker", "logs", "--since", "60s", "--tail", "200", name],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=10,
            check=False,
        )
        return out.stdout.decode("utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return ""
    except FileNotFoundError:
        log("ERROR: docker CLI not found", sys.stderr)
        sys.exit(2)


def collect_fps(containers: List[str]) -> Dict[str, int]:
    fps: Dict[str, int] = {}
    for name in containers:
        for m in FPS_RE.finditer(container_logs(name)):
            fps[m.group(1)] = int(m.group(2))
    return fps


def run_once() -> int:
    containers = gpu_containers()
    if not containers:
        log(f"No GPU services in {COMPOSE_PATH}", sys.stderr)
        return 2
    fps = collect_fps(containers)
    ids = sorted(set(camera_ids()) | set(fps))
    lines = [f"# generated_at={datetime.now().isoformat(timespec='seconds')}"]
    for cam in ids:
        value = fps.get(cam, -1)
        lines.append(f"{cam} - fps: {value}" + ("   # missing FPS log" if value < 0 else ""))
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    bad = sum(1 for cam in ids if fps.get(cam, -1) <= 0)
    log(f"cameras={len(ids)} bad={bad} containers={containers} -> {OUTPUT_PATH}")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--interval", type=int, default=0, help="Lặp mỗi N giây (mặc định chạy 1 lần)")
    args = ap.parse_args()
    if args.interval <= 0:
        sys.exit(run_once())
    while True:
        run_once()
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
