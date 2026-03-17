# Deploying Traffic Watch on Raspberry Pi

## Prerequisites

- Raspberry Pi 4B (4 GB RAM recommended), running Raspberry Pi OS 64-bit (aarch64)
- Python 3.10+
- Docker (for Qdrant)
- Webcam connected via USB

---

## 1. Clone the repository

```bash
git clone https://github.com/your-username/traffic-watch /home/pi/traffic-watch
cd /home/pi/traffic-watch
```

---

## 2. Python environment

```bash
python3.10 -m venv .venv
source .venv/bin/activate
```

Install dependencies. On aarch64 use the dedicated ONNX Runtime wheel:

```bash
pip install --upgrade pip
pip install onnxruntime-aarch64==1.17.1
pip install -r requirements.txt --no-deps onnxruntime  # skip x86 wheel
```

---

## 3. Export model

Copy `yolov8n.pt` to the device and export to INT8:

```bash
python -m cv.export_onnx --weights yolov8n.pt --int8
# → models/yolov8n_int8.onnx  (~3.6 MB, ~72 ms/frame on RPi 4)
```

---

## 4. Environment variables

```bash
cp .env.example .env
# Edit .env: set QDRANT_URL and optionally OPENAI_API_KEY / LLAMA_URL
nano .env
```

---

## 5. Start Qdrant via Docker

```bash
docker compose up -d qdrant
# Verify: curl http://localhost:6333/healthz
```

---

## 6. Install systemd services

Two services are provided:

| Service file | Purpose |
|---|---|
| `traffic-watch-cv.service` | CV detection + tracking loop (webcam → SQLite) |
| `traffic-watch-rag.service` | FastAPI RAG API (port 8000) |

```bash
sudo cp deploy/traffic-watch-cv.service  /etc/systemd/system/
sudo cp deploy/traffic-watch-rag.service /etc/systemd/system/

sudo systemctl daemon-reload

sudo systemctl enable traffic-watch-cv
sudo systemctl enable traffic-watch-rag

sudo systemctl start traffic-watch-cv
sudo systemctl start traffic-watch-rag
```

Check status:

```bash
sudo systemctl status traffic-watch-cv
sudo systemctl status traffic-watch-rag

# Follow logs
journalctl -u traffic-watch-cv -f
journalctl -u traffic-watch-rag -f
```

---

## 7. Install cron jobs

```bash
crontab deploy/crontab.example
crontab -l   # verify
```

This sets up:
- **Re-indexing** every 10 min (SQLite → Qdrant)
- **Log rotation** daily (delete `.log` files older than 7 days)
- Optional rsync to remote server (uncomment the relevant lines)

---

## 8. Smoke test

```bash
# Check detections are being written
sqlite3 logs/detections.db "SELECT count(*) FROM detections;"

# Query the RAG API
curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How many vehicles were detected in the last hour?"}' \
  | python3 -m json.tool
```

---

## 9. Stopping services

```bash
sudo systemctl stop traffic-watch-cv
sudo systemctl stop traffic-watch-rag
docker compose stop qdrant
```
