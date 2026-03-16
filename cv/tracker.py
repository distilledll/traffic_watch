from types import SimpleNamespace

import numpy as np
from ultralytics.trackers.byte_tracker import BYTETracker

DEFAULT_ARGS = SimpleNamespace(
    track_high_thresh=0.5,
    track_low_thresh=0.1,
    new_track_thresh=0.6,
    track_buffer=30,
    match_thresh=0.8,
    mot20=False,
)


class Tracker:
    def __init__(self, frame_rate: int = 15) -> None:
        self.bt = BYTETracker(DEFAULT_ARGS, frame_rate=frame_rate)

    def update(
        self, detections: list[dict], frame_shape: tuple
    ) -> list[dict]:
        """Assign persistent track IDs to detections.

        Args:
            detections: list of dicts {bbox, class, confidence}
            frame_shape: (H, W, C) of the source frame

        Returns:
            Same dicts extended with a ``track_id`` field.
        """
        if not detections:
            self.bt.update(
                np.empty((0, 5), dtype=np.float32), frame_shape[:2]
            )
            return []

        dets = np.array(
            [[*d["bbox"], d["confidence"]] for d in detections],
            dtype=np.float32,
        )

        tracks = self.bt.update(dets, frame_shape[:2])

        results = []
        for t in tracks:
            tid = int(t.track_id)
            tlbr = t.tlbr.tolist()   # [x1, y1, x2, y2]

            # match track bbox to nearest original detection by x1 proximity
            orig = min(
                detections,
                key=lambda d: abs(d["bbox"][0] - tlbr[0]),
            )
            results.append({**orig, "bbox": tlbr, "track_id": tid})

        return results
