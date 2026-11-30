"""Watchdog: restart container GPU nếu CPU thấp bất thường (pipeline treo).

Đọc các service có reserve GPU trong docker-compose.yml, mỗi CHECK_INTERVAL
giây xem `docker stats`; CPU <= CPU_THRESHOLD liên tiếp MAX_LOW_COUNT lần thì
`docker restart`. Yêu cầu: container_name trong compose trùng tên service.

Chạy trên host:  python3 tools/check_service.py
"""
import json
import subprocess
import time
from pathlib import Path

import yaml

COMPOSE_FILE = Path(__file__).resolve().parent.parent / "docker-compose.yml"
CPU_THRESHOLD = 10.0
CHECK_INTERVAL = 60
MAX_LOW_COUNT = 3

low_cpu_counter = {}


def is_gpu_service(service_config):
    try:
        devices = service_config["deploy"]["resources"]["reservations"]["devices"]
        for d in devices:
            if "gpu" in d.get("capabilities", []):
                return True
    except KeyError:
        return False
    return False


def load_gpu_services():
    with open(COMPOSE_FILE, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    services = data.get("services", {})
    gpu_services = []
    for name, config in services.items():
        if is_gpu_service(config):
            gpu_services.append(name)
    return gpu_services


def get_cpu_percent(container_name):
    try:
        cmd = [
            "docker", "stats", container_name,
            "--no-stream",
            "--format", "{{json .}}",
        ]
        result = subprocess.check_output(cmd).decode().strip()
        if not result:
            return None
        data = json.loads(result)
        cpu_str = data["CPUPerc"].replace("%", "").strip()
        return float(cpu_str)
    except Exception as e:
        print(f"[ERROR] get_cpu_percent {container_name}: {e}")
        return None


def restart_container(container_name):
    print(f"[RESTART] {container_name}")
    subprocess.call(["docker", "restart", container_name])


def container_exists(name):
    try:
        result = subprocess.check_output(
            ["docker", "ps", "-a", "--format", "{{.Names}}"]
        ).decode().splitlines()
        return name in result
    except Exception:
        return False


def main():
    services = load_gpu_services()
    print("GPU services:", services)

    for s in services:
        low_cpu_counter[s] = 0

    while True:
        for service in services:
            if not container_exists(service):
                print(f"[WARN] {service} not found")
                continue

            cpu = get_cpu_percent(service)
            if cpu is None:
                continue

            print(f"{service}: {cpu:.2f}%")
            if cpu <= CPU_THRESHOLD:
                low_cpu_counter[service] += 1
            else:
                low_cpu_counter[service] = 0

            if low_cpu_counter[service] >= MAX_LOW_COUNT:
                restart_container(service)
                low_cpu_counter[service] = 0

        time.sleep(CHECK_INTERVAL)


if __name__ == "__main__":
    main()
