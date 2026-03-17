import sqlite3

import numpy as np
import pytest


class TestDetector:
    def test_returns_list_on_blank_frame(self, tmp_path):
        """Detector.detect() must return a list even on a black frame."""
        pytest.importorskip("onnxruntime")
        model_path = "models/yolov8n_int8.onnx"
        import os
        if not os.path.exists(model_path):
            pytest.skip(f"Model not found: {model_path}")

        from cv.detector import Detector
        det = Detector(model_path)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = det.detect(frame)
        assert isinstance(result, list)

    def test_detection_dict_keys(self, tmp_path):
        """Each detection dict must contain bbox, class, confidence."""
        pytest.importorskip("onnxruntime")
        import os
        model_path = "models/yolov8n_int8.onnx"
        if not os.path.exists(model_path):
            pytest.skip(f"Model not found: {model_path}")

        import cv2
        from cv.detector import Detector
        det = Detector(model_path)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        results = det.detect(frame)
        for r in results:
            assert "bbox" in r
            assert "class" in r
            assert "confidence" in r
            assert len(r["bbox"]) == 4


class TestTracker:
    def test_empty_detections(self):
        """Tracker.update() with no detections must return empty list."""
        from cv.tracker import Tracker
        trk = Tracker(frame_rate=15)
        result = trk.update([], (480, 640, 3))
        assert result == []

    def test_track_id_present(self):
        """Tracker.update() must add track_id to each detection."""
        from cv.tracker import Tracker
        trk = Tracker(frame_rate=15)
        detections = [
            {"bbox": [10.0, 20.0, 110.0, 120.0], "class": "car", "confidence": 0.85},
            {"bbox": [200.0, 50.0, 350.0, 180.0], "class": "truck", "confidence": 0.72},
        ]
        results = trk.update(detections, (480, 640, 3))
        for r in results:
            assert "track_id" in r
            assert isinstance(r["track_id"], int)


class TestDetectionLogger:
    def test_creates_table(self, tmp_path):
        """DetectionLogger must create the detections table on init."""
        from cv.logger import DetectionLogger
        db = str(tmp_path / "test.db")
        logger = DetectionLogger(db)
        logger.close()
        conn = sqlite3.connect(db)
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()]
        conn.close()
        assert "detections" in tables

    def test_log_inserts_rows(self, tmp_path):
        """DetectionLogger.log() must persist rows to SQLite."""
        from cv.logger import DetectionLogger
        db = str(tmp_path / "test.db")
        tracked = [
            {
                "track_id": 1,
                "class": "car",
                "bbox": [0.0, 0.0, 100.0, 100.0],
                "confidence": 0.9,
            },
            {
                "track_id": 2,
                "class": "truck",
                "bbox": [150.0, 50.0, 300.0, 200.0],
                "confidence": 0.75,
            },
        ]
        with DetectionLogger(db) as logger:
            logger.log(tracked)

        count = sqlite3.connect(db).execute(
            "SELECT count(*) FROM detections"
        ).fetchone()[0]
        assert count == 2

    def test_log_empty_batch_is_noop(self, tmp_path):
        """DetectionLogger.log([]) must not raise and insert nothing."""
        from cv.logger import DetectionLogger
        db = str(tmp_path / "test.db")
        with DetectionLogger(db) as logger:
            logger.log([])
        count = sqlite3.connect(db).execute(
            "SELECT count(*) FROM detections"
        ).fetchone()[0]
        assert count == 0


class TestIndexer:
    def test_make_chunks_empty(self):
        """make_chunks([]) must return empty list."""
        from rag.indexer import make_chunks
        assert make_chunks([]) == []

    def test_make_chunks_single_window(self):
        """All rows within one hour must produce exactly one chunk."""
        from rag.indexer import make_chunks
        rows = [
            {"ts": "2024-01-15T09:00:00+00:00", "track_id": 1, "class": "car", "confidence": 0.9},
            {"ts": "2024-01-15T09:30:00+00:00", "track_id": 2, "class": "truck", "confidence": 0.8},
            {"ts": "2024-01-15T09:55:00+00:00", "track_id": 3, "class": "car", "confidence": 0.85},
        ]
        chunks = make_chunks(rows, window_hours=1)
        assert len(chunks) == 1
        assert "car" in chunks[0]["metadata"]
        assert chunks[0]["metadata"]["car"] == 2
        assert chunks[0]["metadata"]["unique"] == 3

    def test_make_chunks_multiple_windows(self):
        """Rows spanning two hours must produce two chunks."""
        from rag.indexer import make_chunks
        rows = [
            {"ts": "2024-01-15T08:10:00+00:00", "track_id": 1, "class": "car", "confidence": 0.9},
            {"ts": "2024-01-15T09:05:00+00:00", "track_id": 2, "class": "bus", "confidence": 0.7},
        ]
        chunks = make_chunks(rows, window_hours=1)
        assert len(chunks) == 2

    def test_chunk_text_content(self):
        """Generated chunk text must mention vehicle class and time range."""
        from rag.indexer import make_chunks
        rows = [
            {"ts": "2024-01-15T10:00:00+00:00", "track_id": 1, "class": "motorcycle", "confidence": 0.88},
        ]
        chunks = make_chunks(rows, window_hours=1)
        assert len(chunks) == 1
        text = chunks[0]["text"]
        assert "motorcycle" in text
        assert "10:00" in text


class TestAPI:
    def test_health_endpoint(self):
        """GET /health must return status ok."""
        from fastapi.testclient import TestClient
        from rag.api import app
        client = TestClient(app)
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_ask_empty_question_returns_422(self):
        """POST /ask with empty question must return 422."""
        from fastapi.testclient import TestClient
        from rag.api import app
        client = TestClient(app)
        resp = client.post("/ask", json={"question": "  "})
        assert resp.status_code == 422
