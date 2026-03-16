# Traffic Watch — real-time vehicle detection on Raspberry Pi + RAG over detection logs

> Система видеоаналитики: детекция и трекинг транспорта на ARM-устройстве, структурированное логирование событий, RAG-интерфейс для ответов на вопросы по истории с камеры.

## Стек — ключевые слова для GitHub Topics
> YOLOv8n
OpenCV
ONNX Runtime
ByteTrack
LangChain
Qdrant
RAG
Raspberry Pi
ARM / AARCH64
INT8 quantization
FastAPI
Docker
Python

## Архитектура — два модуля
1. CV-модуль (edge, Raspberry Pi)
Веб-камера → YOLOv8n (ONNX INT8) → ByteTrack → структурированный лог событий в SQLite: timestamp, track_id, class, bbox, confidence. Целевая latency — <80 мс/кадр на CPU.
2. RAG-модуль (поверх лога)
Периодически читает лог → преобразует записи в текстовые чанки → эмбеддит (all-MiniLM) → хранит в Qdrant. FastAPI-эндпоинт принимает вопрос на естественном языке («Сколько грузовиков проехало между 9 и 11?»), ищет релевантные чанки, отвечает через LLM (llama.cpp / OpenAI API).
3. Метрики, которые показываешь в README
FP32 vs INT8 latency, размер модели, mAP на тестовом видео, точность RAG-ответов (3–5 вопросов с ground truth).

## Структура репозитория
``` 
traffic-watch/
├── cv/
│ ├── detector.py # YOLOv8n ONNX inference
│ ├── tracker.py # ByteTrack обёртка
│ ├── logger.py # запись событий в SQLite
│ └── export_onnx.py # FP32→INT8, бенчмарк
├── rag/
│ ├── indexer.py # лог → чанки → Qdrant
│ ├── retriever.py # поиск + rerank
│ └── api.py # FastAPI /ask эндпоинт
├── data/
│ └── sample_video.mp4 # демо-видео
├── notebooks/
│ └── benchmark.ipynb # сравнение FP32 vs INT8
├── docker-compose.yml
└── README.md 
```

## Целевые метрики для README
- <80 мс latency / кадр (INT8, RPi)
- ~2× ускорение после квантизации
- />85% mAP на тестовом видео
- 5/5 RAG-ответы с ground truth

## Примеры вопросов к RAG — показать в README
— «Сколько машин проехало с 9:00 до 11:00?»
— «Когда была максимальная загруженность?»
— «Сколько раз появлялся track_id 42?»
— «Были ли грузовики после 20:00?»