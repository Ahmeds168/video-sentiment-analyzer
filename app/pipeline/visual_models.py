"""Facial expression analysis: OpenCV face detection + ViT expression classifier."""
from __future__ import annotations

import numpy as np


class VisualAnalyzer:
    def __init__(self, settings, device: str):
        self.s = settings
        self.device = device
        self._pipe = None
        self._cascade = None

    def _load(self):
        if self._pipe is None:
            import cv2
            from transformers import pipeline

            self._cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            self._pipe = pipeline("image-classification", model=self.s.face_model,
                                  device=0 if self.device == "cuda" else -1)

    def _largest_face(self, frame: np.ndarray):
        import cv2

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self._cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        m = int(0.15 * max(w, h))
        H, W = frame.shape[:2]
        crop = frame[max(0, y - m):min(H, y + h + m), max(0, x - m):min(W, x + w + m)]
        return crop

    def analyze(self, video_path: str, segments) -> list[dict | None]:
        import cv2
        from PIL import Image

        self._load()
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return [None for _ in segments]
        n = max(1, self.s.frames_per_segment)
        results: list[dict | None] = []
        try:
            for seg in segments:
                times = np.linspace(seg.start, seg.end, n + 2)[1:-1] if n > 1 else [(seg.start + seg.end) / 2]
                crops = []
                for t in times:
                    cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        continue
                    face = self._largest_face(frame)
                    if face is not None and face.size:
                        crops.append(Image.fromarray(cv2.cvtColor(face, cv2.COLOR_BGR2RGB)))
                if not crops:
                    results.append({"expressions": None, "face_ratio": 0.0})
                    continue
                preds = self._pipe(crops, top_k=None)
                if preds and isinstance(preds[0], dict):  # single image -> flat list
                    preds = [preds]
                agg: dict[str, float] = {}
                for p in preds:
                    for e in p:
                        agg[str(e["label"]).lower()] = agg.get(str(e["label"]).lower(), 0.0) + float(e["score"]) / len(preds)
                results.append({"expressions": agg, "face_ratio": round(len(crops) / len(times), 3)})
        finally:
            cap.release()
        return results
