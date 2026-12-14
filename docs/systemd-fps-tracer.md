# Chạy FPS tracer bằng systemd (tuỳ chọn)

`tools/check_fps.py` chạy trên **host** (cần `docker` CLI và `python3-yaml`),
mỗi 30s ghi bảng FPS từng camera ra `logs/camera_fps.log`.

Thay `<USER>` và `<PROJECT_DIR>` (đường dẫn tuyệt đối tới repo) cho đúng máy:

```bash
sudo tee /etc/systemd/system/crowd-fps-tracer.service > /dev/null << 'UNIT'
[Unit]
Description=Crowd DeepStream FPS tracer
After=docker.service network-online.target
Wants=network-online.target
Requires=docker.service

[Service]
Type=simple
User=<USER>
WorkingDirectory=<PROJECT_DIR>
ExecStart=/usr/bin/python3 tools/check_fps.py --interval 30
Restart=on-failure
RestartSec=10
StandardOutput=append:<PROJECT_DIR>/logs/check_fps.systemd.log
StandardError=append:<PROJECT_DIR>/logs/check_fps.systemd.log

[Install]
WantedBy=multi-user.target
UNIT

sudo systemctl daemon-reload
sudo systemctl enable --now crowd-fps-tracer.service
```

Kiểm tra:

```bash
sudo systemctl status crowd-fps-tracer.service
tail -n 20 logs/camera_fps.log
```

Gỡ bỏ:

```bash
sudo systemctl disable --now crowd-fps-tracer.service
sudo rm /etc/systemd/system/crowd-fps-tracer.service
sudo systemctl daemon-reload
```
