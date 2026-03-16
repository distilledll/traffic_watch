import argparse
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


class Detector:
    def __init__(
        self,
        model_path: str,
        conf_thres: float = 0.4,
        iou_thres: float = 0.45,
    ) -> None:
        self.sess = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.sess.get_inputs()[0].name
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        img = cv2.resize(frame, (640, 640))
        img = img[:, :, ::-1]                       # BGR → RGB
        img = img.transpose(2, 0, 1)               # HWC → CHW
        img = np.expand_dims(img, 0).astype(np.float32) / 255.0
        return img

    def postprocess(
        self, output: list, orig_shape: tuple
    ) -> list[dict]:
        preds = output[0][0].T                     # (8400, 84)
        scores = preds[:, 4:].max(axis=1)
        mask = scores > self.conf_thres
        preds = preds[mask]
        scores = scores[mask]
        class_ids = preds[:, 4:].argmax(axis=1)

        vehicle_mask = np.isin(class_ids, list(VEHICLE_CLASSES.keys()))
        preds = preds[vehicle_mask]
        scores = scores[vehicle_mask]
        class_ids = class_ids[vehicle_mask]

        if len(preds) == 0:
            return []

        h, w = orig_shape[:2]
        boxes = preds[:, :4].copy()
        boxes[:, [0, 2]] *= w / 640
        boxes[:, [1, 3]] *= h / 640

        # cx, cy, w, h → x1, y1, x2, y2
        x1 = boxes[:, 0] - boxes[:, 2] / 2
        y1 = boxes[:, 1] - boxes[:, 3] / 2
        x2 = boxes[:, 0] + boxes[:, 2] / 2
        y2 = boxes[:, 1] + boxes[:, 3] / 2

        nms_boxes = np.stack(
            [x1, y1, x2 - x1, y2 - y1], axis=1
        ).tolist()
        indices = cv2.dnn.NMSBoxes(
            nms_boxes, scores.tolist(), self.conf_thres, self.iou_thres
        )

        results = []
        for i in indices.flatten() if len(indices) else []:
            results.append(
                {
                    "bbox": [
                        float(x1[i]),
                        float(y1[i]),
                        float(x2[i]),
                        float(y2[i]),
                    ],
                    "class": VEHICLE_CLASSES.get(int(class_ids[i]), "vehicle"),
                    "confidence": float(scores[i]),
                }
            )
        return results

    def detect(self, frame: np.ndarray) -> list[dict]:
        inp = self.preprocess(frame)
        out = self.sess.run(None, {self.input_name: inp})
        return self.postprocess(out, frame.shape)


def run(source: str | int, model_path: str) -> None:
    from cv.tracker import Tracker
    from cv.logger import DetectionLogger

    det = Detector(model_path)
    trk = Tracker(frame_rate=15)
    logger = DetectionLogger()

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source}")

    print(f"[detector] started  source={source}  model={model_path}")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            detections = det.detect(frame)
            tracked = trk.update(detections, frame.shape)
            if tracked:
                logger.log(tracked)
    finally:
        cap.release()
        logger.close()
        print("[detector] stopped")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run YOLOv8n ONNX vehicle detection + tracking."
    )
    ap.add_argument(
        "--source",
        default="0",
        help="Video source: camera index (0) or path to video file",
    )
    ap.add_argument(
        "--model",
        default="models/yolov8n_int8.onnx",
        help="Path to ONNX model (default: models/yolov8n_int8.onnx)",
    )
    args = ap.parse_args()
    src = int(args.source) if args.source.isdigit() else args.source
    run(src, args.model)


if __name__ == "__main__":
    main()
