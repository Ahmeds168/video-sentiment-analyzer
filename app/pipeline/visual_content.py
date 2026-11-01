"""Visually disturbing content: CLIP zero-shot image classification on sampled frames.

Every `interval_seconds` a frame is scored against the prompts in
config/visual_content.yaml (violence, blood/gore, weapons, dead bodies,
nudity, self-harm, explosions, accidents) plus neutral prompts. Frames that
score above the low threshold keep a small, heavily blurred thumbnail for the
report - the clear frame is never stored.
"""
from __future__ import annotations

import base64
import io

from .fusion import frame_category_scores


def blurred_thumbnail(rgb_image, width: int = 112, radius: float = 7) -> str:
    """PIL image -> small, strongly blurred JPEG data URI."""
    from PIL import ImageFilter

    img = rgb_image.copy()
    img.thumbnail((width, width * 2))
    img = img.filter(ImageFilter.GaussianBlur(radius=radius))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=45)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def verified_score(clip_score: float, check_prob: float, verify: dict) -> float:
    """Both models must agree: keep the lower of CLIP's score and the rescaled classifier probability."""
    floor, full = float(verify.get("floor", 0.4)), float(verify.get("full_at", 0.9))
    second = min(1.0, max(0.0, (check_prob - floor) / max(1e-6, full - floor)))
    return round(min(clip_score, second), 4)


def sample_times(duration: float, interval: float, max_frames: int) -> tuple[list[float], float]:
    if duration <= 0:
        return [], interval
    step = max(interval, duration / max(1, max_frames))
    times, t = [], min(step / 2, duration / 2)
    while t < duration:
        times.append(round(t, 2))
        t += step
    return times, round(step, 2)


class VisualContentAnalyzer:
    def __init__(self, settings, device: str, config: dict):
        self.s = settings
        self.device = device
        self.cfg = config
        self._pipe = None
        self._nsfw = None
        self.verify = {c["id"]: c["verify"] for c in config["categories"] if c.get("verify")}
        self.prompts = [p for c in config["categories"] for p in c["prompts"]] + list(config.get("neutral_prompts", []))

    @property
    def pipe(self):
        if self._pipe is None:
            from transformers import pipeline

            self._pipe = pipeline("zero-shot-image-classification", model=self.s.visual_content_model,
                                  device=0 if self.device == "cuda" else -1)
        return self._pipe

    @property
    def nsfw(self):
        if self._nsfw is None:
            from transformers import pipeline

            self._nsfw = pipeline("image-classification", model=self.s.nsfw_model,
                                  device=0 if self.device == "cuda" else -1)
        return self._nsfw

    def _nsfw_probs(self, images) -> list[float]:
        out = self.nsfw(images, batch_size=16)
        if out and isinstance(out[0], dict):
            out = [out]
        return [next((float(d["score"]) for d in o if d["label"].lower() in ("nsfw", "porn", "sexy", "hentai")), 0.0)
                for o in out]

    def _verify(self, images, scores_list):
        """Run the second-opinion model only on frames CLIP flagged for a verified category."""
        if not self.verify or getattr(self.s, "nsfw_model", "off") == "off":
            return
        idx = [i for i, sc in enumerate(scores_list) if any(sc.get(cid, 0.0) > 0 for cid in self.verify)]
        if not idx:
            return
        probs = self._nsfw_probs([images[i] for i in idx])
        for i, p in zip(idx, probs):
            for cid, rule in self.verify.items():
                if scores_list[i].get(cid, 0.0) > 0:
                    scores_list[i][cid] = verified_score(scores_list[i][cid], p, rule)

    def _classify(self, images) -> list[dict[str, float]]:
        out = self.pipe(images, candidate_labels=self.prompts, batch_size=16)
        if out and isinstance(out[0], dict):      # a single image comes back flat
            out = [out]
        return [{d["label"]: float(d["score"]) for d in o} for o in out]

    def analyze(self, video_path: str, duration: float, low: float, progress=None) -> dict | None:
        import cv2
        from PIL import Image

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return None
        times, step = sample_times(duration, float(self.cfg.get("interval_seconds", 2)),
                                   int(self.cfg.get("max_frames", 900)))
        frames, thumbs = [], {}
        width, radius = int(self.cfg.get("thumbnail_px", 112)), float(self.cfg.get("blur_radius", 7))
        try:
            batch_t, batch_img = [], []

            def flush():
                if not batch_img:
                    return
                all_scores = [frame_category_scores(p, self.cfg) for p in self._classify(batch_img)]
                self._verify(batch_img, all_scores)
                for t, img, scores in zip(batch_t, batch_img, all_scores):
                    frames.append({"t": t, "scores": scores})
                    if max(scores.values(), default=0.0) >= low:
                        thumbs[str(t)] = blurred_thumbnail(img, width, radius)
                batch_t.clear()
                batch_img.clear()

            for n, t in enumerate(times):
                cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                batch_t.append(t)
                batch_img.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                if len(batch_img) >= 16:
                    flush()
                    if progress:
                        progress((n + 1) / len(times))
            flush()
        finally:
            cap.release()
        if not frames:
            return None
        return {"interval": step, "model": self.s.visual_content_model, "frames": frames, "thumbs": thumbs}
