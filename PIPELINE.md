# 🚗 Traffic Watch — Implementation Pipeline

> Подробный план реализации проекта по этапам. Каждый этап независим и может быть верифицирован отдельно.

---

## Этап 0. Подготовка окружения

### 0.1 Репозиторий и структура директорий

```bash
mkdir -p traffic-watch/{cv,rag,data,models,logs,notebooks}
cd traffic-watch
git init
```

Создать файлы-заглушки:
```
traffic-watch/
├── cv/
│   ├── __init__.py
│   ├── detector.py
│   ├── tracker.py
│   ├── logger.py
│   └── export_onnx.py
├── rag/
│   ├── __init__.py
│   ├── indexer.py
│   ├── retriever.py
│   └── api.py
├── data/
│   └── sample_video.mp4      # скачать subset VIRAT dataset
├── models/                   # .onnx модели
├── logs/                     # detections.db
├── notebooks/
│   └── benchmark.ipynb
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── README.md
```

### 0.2 Python-окружение

```bash
python3.10 -m venv .venv
source .venv/bin/activate
```

### 0.3 `requirements.txt`

```
# CV
ultralytics>=8.0.0
onnxruntime>=1.17.1          # CPU / на RPi: onnxruntime-aarch64
opencv-python-headless>=4.9
numpy>=1.24

# Tracking
lap>=0.4                     # зависимость ByteTrack

# RAG
fastapi>=0.110
uvicorn[standard]>=0.29
qdrant-client>=1.8
sentence-transformers>=2.7   # all-MiniLM-L6-v2
langchain>=0.1
langchain-community>=0.0.30
openai>=1.0                  # опционально

# Utils
python-dotenv>=1.0
pydantic>=2.0
```

```bash
pip install -r requirements.txt
```

---

## Этап 1. CV-модуль — экспорт модели

**Файл:** `cv/export_onnx.py`

### 1.1 Задача

Экспортировать `yolov8n.pt` (FP32 PyTorch) в ONNX INT8 для запуска на Raspberry Pi без GPU.

### 1.2 Реализация

```python
# cv/export_onnx.py
from ultralytics import YOLO
import argparse, time, onnxruntime as ort, numpy as np

def export(weights: str, int8: bool):
    model = YOLO(weights)
    model.export(format="onnx", imgsz=640, dynamic=False,
                 int8=int8, simplify=True)

def benchmark(onnx_path: str, runs: int = 50):
    sess = ort.InferenceSession(onnx_path,
                                providers=["CPUExecutionProvider"])
    inp = {sess.get_inputs()[0].name:
           np.random.rand(1, 3, 640, 640).astype(np.float32)}
    # warmup
    for _ in range(5):
        sess.run(None, inp)
    t0 = time.perf_counter()
    for _ in range(runs):
        sess.run(None, inp)
    return (time.perf_counter() - t0) / runs * 1000  # ms

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--int8", action="store_true")
    args = ap.parse_args()
    export(args.weights, args.int8)
    suffix = "_int8" if args.int8 else "_fp32"
    path = args.weights.replace(".pt", f"{suffix}.onnx")
    ms = benchmark(path)
    print(f"Latency: {ms:.1f} ms/frame  |  model: {path}")
```

### 1.3 Запуск

```bash
python cv/export_onnx.py --weights yolov8n.pt --int8
# → models/yolov8n_int8.onnx
```

### 1.4 Проверка

- Файл `models/yolov8n_int8.onnx` создан (~3.6 MB)
- Latency на RPi 4 ≈ 72 ms/frame
- Latency на x86 CPU — существенно ниже

---

## Этап 2. CV-модуль — детектор

**Файл:** `cv/detector.py`

### 2.1 Задача

ONNX Runtime inference wrapper: предобработка кадра → inference → постобработка NMS → список боксов.

### 2.2 Реализация

```python
# cv/detector.py
import onnxruntime as ort
import numpy as np
import cv2

CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

class Detector:
    def __init__(self, model_path: str, conf_thres=0.4, iou_thres=0.45):
        self.sess = ort.InferenceSession(model_path,
                                         providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.conf = conf_thres
        self.iou  = iou_thres

    def preprocess(self, frame: np.ndarray):
        img = cv2.resize(frame, (640, 640))
        img = img[:, :, ::-1].transpose(2, 0, 1)          # BGR→RGB, HWC→CHW
        img = np.expand_dims(img, 0).astype(np.float32) / 255.0
        return img

    def postprocess(self, output, orig_shape):
        # output shape: (1, 84, 8400)
        preds = output[0][0].T                             # (8400, 84)
        scores = preds[:, 4:].max(axis=1)
        mask = scores > self.conf
        preds = preds[mask]
        scores = scores[mask]
        class_ids = preds[:, 4:].argmax(axis=1)

        # filter vehicle classes only
        vehicle_mask = np.isin(class_ids, list(CLASSES.keys()))
        preds, scores, class_ids = (preds[vehicle_mask],
                                    scores[vehicle_mask],
                                    class_ids[vehicle_mask])

        boxes = preds[:, :4]                               # cx, cy, w, h
        # scale to orig frame
        h, w = orig_shape[:2]
        boxes[:, [0, 2]] *= w / 640
        boxes[:, [1, 3]] *= h / 640
        # cx,cy,w,h → x1,y1,x2,y2
        x1 = boxes[:, 0] - boxes[:, 2] / 2
        y1 = boxes[:, 1] - boxes[:, 3] / 2
        x2 = boxes[:, 0] + boxes[:, 2] / 2
        y2 = boxes[:, 1] + boxes[:, 3] / 2

        indices = cv2.dnn.NMSBoxes(
            np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist(),
            scores.tolist(), self.conf, self.iou)

        results = []
        for i in (indices.flatten() if len(indices) else []):
            results.append({
                "bbox": [float(x1[i]), float(y1[i]),
                          float(x2[i]), float(y2[i])],
                "class": CLASSES.get(class_ids[i], "vehicle"),
                "confidence": float(scores[i]),
            })
        return results

    def detect(self, frame: np.ndarray):
        inp = self.preprocess(frame)
        out = self.sess.run(None, {self.input_name: inp})
        return self.postprocess(out, frame.shape)
```

### 2.3 Проверка (unit-test)

```python
det = Detector("models/yolov8n_int8.onnx")
frame = cv2.imread("data/test_frame.jpg")
boxes = det.detect(frame)
assert isinstance(boxes, list)
```

---

## Этап 3. CV-модуль — трекер

**Файл:** `cv/tracker.py`

### 3.1 Задача

Обернуть ByteTrack (входит в Ultralytics) для назначения устойчивых `track_id` каждому боксу между кадрами.

### 3.2 Реализация

```python
# cv/tracker.py
import numpy as np
from ultralytics.trackers.byte_tracker import BYTETracker
from types import SimpleNamespace

DEFAULT_ARGS = SimpleNamespace(
    track_high_thresh=0.5,
    track_low_thresh=0.1,
    new_track_thresh=0.6,
    track_buffer=30,
    match_thresh=0.8,
    mot20=False,
)

class Tracker:
    def __init__(self, frame_rate: int = 15):
        self.bt = BYTETracker(DEFAULT_ARGS, frame_rate=frame_rate)

    def update(self, detections: list, frame_shape: tuple) -> list:
        """
        detections: список dict {bbox, class, confidence}
        Возвращает те же dict + поле track_id
        """
        if not detections:
            return []

        dets = np.array([
            [*d["bbox"], d["confidence"]] for d in detections
        ], dtype=np.float32)                               # (N, 5)

        tracks = self.bt.update(dets, frame_shape[:2])

        results = []
        for t in tracks:
            tid  = int(t.track_id)
            bbox = t.tlbr.tolist()
            # сопоставить с ближайшим детектом
            orig = min(detections,
                       key=lambda d: abs(d["bbox"][0] - bbox[0]))
            results.append({**orig, "bbox": bbox, "track_id": tid})
        return results
```

### 3.3 Проверка

```python
tracker = Tracker()
tracked = tracker.update(boxes, frame.shape)
assert all("track_id" in t for t in tracked)
```

---

## Этап 4. CV-модуль — логгер SQLite

**Файл:** `cv/logger.py`

### 4.1 Схема БД

```sql
CREATE TABLE IF NOT EXISTS detections (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   TEXT    NOT NULL,   -- ISO 8601
    track_id    INTEGER NOT NULL,
    class       TEXT    NOT NULL,
    x1          REAL, y1 REAL,
    x2          REAL, y2 REAL,
    confidence  REAL
);
CREATE INDEX IF NOT EXISTS idx_ts ON detections(timestamp);
```

### 4.2 Реализация

```python
# cv/logger.py
import sqlite3
from datetime import datetime, timezone

CREATE_SQL = """
CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    track_id  INTEGER NOT NULL,
    class     TEXT NOT NULL,
    x1 REAL, y1 REAL, x2 REAL, y2 REAL,
    confidence REAL
);
CREATE INDEX IF NOT EXISTS idx_ts ON detections(timestamp);
"""

class DetectionLogger:
    def __init__(self, db_path: str = "logs/detections.db"):
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.executescript(CREATE_SQL)
        self.conn.commit()

    def log(self, tracked: list):
        ts = datetime.now(timezone.utc).isoformat()
        rows = [(ts,
                 t["track_id"],
                 t["class"],
                 *t["bbox"],
                 t["confidence"]) for t in tracked]
        self.conn.executemany(
            "INSERT INTO detections "
            "(timestamp, track_id, class, x1, y1, x2, y2, confidence) "
            "VALUES (?,?,?,?,?,?,?,?)",
            rows,
        )
        self.conn.commit()

    def close(self):
        self.conn.close()
```

---

## Этап 5. CV-модуль — основной цикл

**Файл:** `cv/detector.py` (дополнение — `main`)

### 5.1 Реализация

```python
# cv/detector.py — добавить в конец файла
import argparse, cv2
from cv.tracker import Tracker
from cv.logger  import DetectionLogger

def run(source, model_path):
    det    = Detector(model_path)
    trk    = Tracker(frame_rate=15)
    logger = DetectionLogger()

    cap = cv2.VideoCapture(source)
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            boxes   = det.detect(frame)
            tracked = trk.update(boxes, frame.shape)
            if tracked:
                logger.log(tracked)
    finally:
        cap.release()
        logger.close()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=0)
    ap.add_argument("--model",  default="models/yolov8n_int8.onnx")
    args = ap.parse_args()
    run(int(args.source) if str(args.source).isdigit() else args.source,
        args.model)
```

### 5.2 Запуск

```bash
# Видеофайл
python -m cv.detector --source data/sample_video.mp4 \
                      --model models/yolov8n_int8.onnx

# Веб-камера (RPi)
python -m cv.detector --source 0 --model models/yolov8n_int8.onnx
```

### 5.3 Проверка

```bash
sqlite3 logs/detections.db "SELECT count(*) FROM detections;"
# → > 0
sqlite3 logs/detections.db "SELECT * FROM detections LIMIT 3;"
```

---

## Этап 6. RAG-модуль — индексер

**Файл:** `rag/indexer.py`

### 6.1 Задача

Периодически читать строки из SQLite → группировать по временным окнам (1 час) → формировать текстовые чанки → эмбеддить `all-MiniLM-L6-v2` → загружать в Qdrant.

### 6.2 `docker-compose.yml` для Qdrant

```yaml
version: "3.9"
services:
  qdrant:
    image: qdrant/qdrant:v1.9.1
    ports:
      - "6333:6333"
    volumes:
      - qdrant_data:/qdrant/storage
volumes:
  qdrant_data:
```

```bash
docker-compose up -d qdrant
```

### 6.3 Реализация индексера

```python
# rag/indexer.py
import sqlite3, argparse
from datetime import datetime, timedelta, timezone
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import (Distance, VectorParams,
                                   PointStruct)

COLLECTION = "traffic_logs"
EMBED_DIM  = 384          # all-MiniLM-L6-v2
WINDOW_H   = 1            # часовые чанки

def fetch_rows(db_path: str) -> list[dict]:
    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        "SELECT timestamp, track_id, class, confidence "
        "FROM detections ORDER BY timestamp"
    ).fetchall()
    conn.close()
    return [{"ts": r[0], "track_id": r[1],
             "class": r[2], "confidence": r[3]} for r in rows]

def make_chunks(rows: list[dict], window_hours: int = WINDOW_H):
    """Группировать строки по часовым окнам → текст."""
    if not rows:
        return []
    chunks = []
    t_start = datetime.fromisoformat(rows[0]["ts"]).replace(
        minute=0, second=0, microsecond=0)
    t_end   = t_start + timedelta(hours=window_hours)
    bucket  = []

    for r in rows:
        ts = datetime.fromisoformat(r["ts"])
        if ts < t_end:
            bucket.append(r)
        else:
            if bucket:
                chunks.append(_bucket_to_text(bucket, t_start, t_end))
            t_start = t_end
            t_end   = t_start + timedelta(hours=window_hours)
            bucket  = [r]
    if bucket:
        chunks.append(_bucket_to_text(bucket, t_start, t_end))
    return chunks

def _bucket_to_text(bucket, t_start, t_end):
    from collections import Counter
    counts  = Counter(r["class"] for r in bucket)
    uniq    = len({r["track_id"] for r in bucket})
    summary = ", ".join(f"{v} {k}(s)" for k, v in counts.items())
    return {
        "id":   f"{t_start.isoformat()}_{t_end.isoformat()}",
        "text": (
            f"From {t_start.strftime('%H:%M')} to {t_end.strftime('%H:%M')} "
            f"on {t_start.date()}: {summary} detected. "
            f"{uniq} unique vehicles by track ID."
        ),
        "metadata": {
            "start": t_start.isoformat(),
            "end":   t_end.isoformat(),
            "total": len(bucket),
            "unique": uniq,
            **{k: v for k, v in Counter(
                r["class"] for r in bucket).items()},
        },
    }

def index(db_path: str, qdrant_url: str = "http://localhost:6333"):
    rows   = fetch_rows(db_path)
    chunks = make_chunks(rows)
    if not chunks:
        print("No data to index.")
        return

    model  = SentenceTransformer("all-MiniLM-L6-v2")
    client = QdrantClient(url=qdrant_url)

    client.recreate_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=EMBED_DIM,
                                     distance=Distance.COSINE),
    )

    vectors = model.encode([c["text"] for c in chunks]).tolist()
    points  = [
        PointStruct(id=i,
                    vector=vectors[i],
                    payload={"text": chunks[i]["text"],
                             **chunks[i]["metadata"]})
        for i in range(len(chunks))
    ]
    client.upsert(collection_name=COLLECTION, points=points)
    print(f"Indexed {len(points)} chunks into Qdrant.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db",  default="logs/detections.db")
    ap.add_argument("--qdrant", default="http://localhost:6333")
    args = ap.parse_args()
    index(args.db, args.qdrant)
```

### 6.4 Запуск

```bash
python rag/indexer.py --db logs/detections.db
```

---

## Этап 7. RAG-модуль — ретривер

**Файл:** `rag/retriever.py`

### 7.1 Реализация

```python
# rag/retriever.py
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

COLLECTION = "traffic_logs"

class Retriever:
    def __init__(self, qdrant_url: str = "http://localhost:6333",
                 top_k: int = 5):
        self.model  = SentenceTransformer("all-MiniLM-L6-v2")
        self.client = QdrantClient(url=qdrant_url)
        self.top_k  = top_k

    def retrieve(self, query: str) -> list[dict]:
        vec = self.model.encode(query).tolist()
        hits = self.client.search(
            collection_name=COLLECTION,
            query_vector=vec,
            limit=self.top_k,
        )
        return [{"text": h.payload["text"],
                 "score": h.score,
                 "chunk_id": h.id} for h in hits]
```

---

## Этап 8. RAG-модуль — FastAPI `/ask`

**Файл:** `rag/api.py`

### 8.1 Реализация

```python
# rag/api.py
import time, os
from fastapi import FastAPI
from pydantic import BaseModel
from rag.retriever import Retriever
from langchain.chat_models import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage

app       = FastAPI(title="Traffic Watch RAG API")
retriever = Retriever(qdrant_url=os.getenv("QDRANT_URL",
                                            "http://localhost:6333"))

OPENAI_KEY = os.getenv("OPENAI_API_KEY")
USE_LOCAL  = not OPENAI_KEY        # переключение local ↔ OpenAI

SYSTEM_PROMPT = (
    "You are a traffic analyst assistant. "
    "Answer questions based ONLY on the provided detection log excerpts. "
    "Be concise and precise. Include numbers where available."
)

class AskRequest(BaseModel):
    question: str

class AskResponse(BaseModel):
    answer:     str
    sources:    list[str]
    latency_ms: int

def get_llm_answer(question: str, context_chunks: list[dict]) -> str:
    context = "\n\n".join(c["text"] for c in context_chunks)
    prompt  = f"Context:\n{context}\n\nQuestion: {question}"

    if USE_LOCAL:
        # llama.cpp через OpenAI-совместимый сервер
        llm = ChatOpenAI(
            base_url=os.getenv("LLAMA_URL", "http://localhost:8080/v1"),
            api_key="no-key",
            model="local-model",
            temperature=0,
        )
    else:
        llm = ChatOpenAI(api_key=OPENAI_KEY,
                         model="gpt-4o-mini",
                         temperature=0)

    messages = [SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=prompt)]
    return llm(messages).content

@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    t0     = time.perf_counter()
    chunks = retriever.retrieve(req.question)
    answer = get_llm_answer(req.question, chunks)
    ms     = int((time.perf_counter() - t0) * 1000)
    return AskResponse(
        answer=answer,
        sources=[f"chunk_{c['chunk_id']}" for c in chunks],
        latency_ms=ms,
    )

@app.get("/health")
def health():
    return {"status": "ok"}
```

### 8.2 Конфигурация `.env`

```ini
# .env.example
QDRANT_URL=http://localhost:6333
OPENAI_API_KEY=             # оставить пустым для local llama.cpp
LLAMA_URL=http://localhost:8080/v1
```

### 8.3 Запуск

```bash
uvicorn rag.api:app --host 0.0.0.0 --port 8000 --reload
```

---

## Этап 9. Notebook — бенчмарк FP32 vs INT8

**Файл:** `notebooks/benchmark.ipynb`

### 9.1 Содержание ноутбука

1. Загрузка FP32 и INT8 моделей через `onnxruntime`
2. Прогон 100 кадров из `data/sample_video.mp4`
3. Измерение latency (mean, p95, p99) для каждой модели
4. Вычисление mAP@0.5 на тестовой выборке
5. Сравнительные графики: latency boxplot, mAP bar chart
6. Вывод таблицы результатов (соответствует таблице в README)

---

## Этап 10. Интеграционное тестирование

### 10.1 End-to-end тест

```bash
# 1. Запустить детектор на тестовом видео
python -m cv.detector --source data/sample_video.mp4 \
                      --model models/yolov8n_int8.onnx

# 2. Проверить БД
sqlite3 logs/detections.db "SELECT count(*) FROM detections;"

# 3. Запустить Qdrant
docker-compose up -d qdrant

# 4. Проиндексировать
python rag/indexer.py --db logs/detections.db

# 5. Запустить API
uvicorn rag.api:app --host 0.0.0.0 --port 8000 &

# 6. Тестовый запрос
curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How many trucks were detected?"}' | python -m json.tool
```

### 10.2 Smoke-тесты (`tests/test_smoke.py`)

```python
from cv.logger  import DetectionLogger
from cv.tracker import Tracker
from cv.detector import Detector
import numpy as np, cv2, os

def test_detector_output_shape():
    det = Detector("models/yolov8n_int8.onnx")
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    result = det.detect(frame)
    assert isinstance(result, list)

def test_logger_writes_db(tmp_path):
    db = str(tmp_path / "test.db")
    logger = DetectionLogger(db)
    logger.log([{"track_id": 1, "class": "car",
                 "bbox": [0,0,100,100], "confidence": 0.9}])
    logger.close()
    import sqlite3
    cnt = sqlite3.connect(db).execute(
        "SELECT count(*) FROM detections").fetchone()[0]
    assert cnt == 1

def test_retriever_returns_list():
    from rag.retriever import Retriever
    r = Retriever()
    results = r.retrieve("cars in the morning")
    assert isinstance(results, list)
```

```bash
pytest tests/ -v
```

---

## Этап 11. Деплой на Raspberry Pi

### 11.1 Установка зависимостей

```bash
# На RPi (aarch64)
pip install onnxruntime-aarch64==1.17.1
pip install opencv-python-headless ultralytics
```

### 11.2 Автозапуск (systemd)

```ini
# /etc/systemd/system/traffic-watch.service
[Unit]
Description=Traffic Watch CV Module
After=network.target

[Service]
ExecStart=/home/pi/traffic-watch/.venv/bin/python \
          -m cv.detector \
          --source 0 \
          --model /home/pi/traffic-watch/models/yolov8n_int8.onnx
WorkingDirectory=/home/pi/traffic-watch
Restart=always
User=pi

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable traffic-watch
sudo systemctl start traffic-watch
```

### 11.3 Передача логов на сервер (опционально)

```bash
# Rsync каждые 10 минут через cron
*/10 * * * * rsync -az logs/detections.db user@server:/data/
```

---

## Этап 12. Roadmap (следующие итерации)

| Фича | Приоритет | Описание |
|------|-----------|----------|
| RTSP stream | High | Заменить `cv2.VideoCapture(0)` на RTSP URL |
| Vehicle counting per lane | Medium | Разбить кадр на ROI-зоны, считать пересечения |
| Telegram bot | Medium | `python-telegram-bot` → вызывать `/ask` endpoint |
| TFLite export | Low | `export_onnx.py` дополнить форматом `tflite` |
| Web dashboard | Low | React + WebSocket: live детекции + replay логов |

---

## Сводная таблица этапов

| № | Этап | Файл(ы) | Статус |
|---|------|---------|--------|
| 0 | Подготовка окружения | `requirements.txt`, `.env` | ⬜ |
| 1 | Экспорт модели ONNX INT8 | `cv/export_onnx.py` | ⬜ |
| 2 | Детектор (ONNX inference) | `cv/detector.py` | ⬜ |
| 3 | Трекер (ByteTrack) | `cv/tracker.py` | ⬜ |
| 4 | Логгер SQLite | `cv/logger.py` | ⬜ |
| 5 | Основной цикл CV | `cv/detector.py` (main) | ⬜ |
| 6 | RAG индексер | `rag/indexer.py` | ⬜ |
| 7 | RAG ретривер | `rag/retriever.py` | ⬜ |
| 8 | FastAPI `/ask` | `rag/api.py` | ⬜ |
| 9 | Benchmark notebook | `notebooks/benchmark.ipynb` | ⬜ |
| 10 | Интеграционные тесты | `tests/test_smoke.py` | ⬜ |
| 11 | Деплой на RPi | `systemd`, `cron` | ⬜ |
| 12 | Roadmap фичи | — | 🔜 |
