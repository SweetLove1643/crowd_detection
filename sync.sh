# Kéo code từ server về máy (xem trước, chưa copy thật)
wsl -d Ubuntu /home/quan/sync_crow_detection.sh pull -n

# Kéo code từ server về máy (thật)
wsl -d Ubuntu /home/quan/sync_crow_detection.sh pull

wsl -d Ubuntu /home/quan/sync_crow_detection.sh pull-logs

# Đẩy code từ máy lên server (xem trước)
wsl -d Ubuntu /home/quan/sync_crow_detection.sh push -n

# Đẩy code từ máy lên server (thật)
wsl -d Ubuntu /home/quan/sync_crow_detection.sh push



git checkout main
git checkout old-main -- .
git commit -m "Sync code from old-main"