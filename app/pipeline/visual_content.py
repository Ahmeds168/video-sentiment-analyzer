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


# words that identify ShieldGemma's built-in policy keys, whatever their exact spelling in a release
BUILTIN_POLICY_WORDS = {"sexual": "sex", "violence": "violen", "dangerous": "danger"}


class SafetyChecker:
    """ShieldGemma 2: asks, per frame and policy, whether the image breaks the policy.
    Loaded only when CLIP has flagged frames, in 4-bit, and released straight after."""

    def __init__(self, settings, device: str, cfg: dict):
        self.name = settings.safety_model
        self.cache_dir = getattr(settings, "safety_cache_dir", None)
        self.device = device
        self.custom = dict((cfg.get("safety") or {}).get("custom_policies") or {})
        self._model = self._proc = None
        self._keys: dict[str, str] = {}

    def _load(self):
        if self._model is not None:
            return
        import torch
        import transformers as T

        kwargs = {}
        if self.device == "cuda":
            try:   # Gemma overflows in float16 on older GPUs such as the T4: compute in float32
                kwargs["quantization_config"] = T.BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float32)
            except Exception:
                kwargs["torch_dtype"] = torch.float32
            kwargs["device_map"] = "cuda"
        else:
            kwargs["torch_dtype"] = torch.float32
        if self.cache_dir:
            kwargs["cache_dir"] = self.cache_dir
        self._proc = T.AutoProcessor.from_pretrained(self.name, **({"cache_dir": self.cache_dir} if self.cache_dir else {}))
        self._model = T.ShieldGemma2ForImageClassification.from_pretrained(self.name, **kwargs).eval()
        builtin = list(getattr(self._proc, "policy_definitions", {}) or {})
        for policy, word in BUILTIN_POLICY_WORDS.items():
            key = next((k for k in builtin if word in k.lower()), None)
            if key:
                self._keys[policy] = key

    def check(self, image, policies: list[str]) -> dict[str, float]:
        """Probability that the image breaks each policy (0..1)."""
        self._load()
        import torch

        keys = [self._keys.get(p, p) for p in policies]
        inputs = self._proc(images=[image], policies=keys, custom_policies=self.custom,
                            return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            out = self._model(**inputs)
        yes = out.probabilities[:, 0].float().tolist()       # column 0 = "Yes, it breaks the policy"
        return {p: float(v) for p, v in zip(policies, yes)}

    def close(self):
        self._model = self._proc = None
        try:
            import gc
            import torch
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            pass


def apply_safety(frames: list[dict], images: dict[int, object], checks: dict[str, dict], checker,
                 rule: dict, max_frames: int = 120) -> int:
    """Second opinion on frames CLIP flagged for a category with a safety_check. Each such frame keeps
    the lower of CLIP's score and the rescaled ShieldGemma probability. Returns frames checked.
    images: frame index -> PIL image (only flagged frames are kept in memory)."""
    flagged = [(i, max(frames[i]["scores"].get(c, 0.0) for c in checks)) for i in images
               if any(frames[i]["scores"].get(c, 0.0) > 0 for c in checks)]
    flagged = sorted(flagged, key=lambda x: -x[1])[:max_frames]
    for i, _ in flagged:
        scores = frames[i]["scores"]
        cats = [c for c in checks if scores.get(c, 0.0) > 0]
        policies = sorted({checks[c]["policy"] for c in cats})
        probs = checker.check(images[i], policies)
        for c in cats:
            scores[c] = verified_score(scores[c], probs.get(checks[c]["policy"], 0.0), rule)
    # frames over the limit that weren't checked keep no unconfirmed flag
    checked = {i for i, _ in flagged}
    for i in images:
        if i not in checked:
            for c in checks:
                if frames[i]["scores"].get(c, 0.0) > 0:
                    frames[i]["scores"][c] = 0.0
    return len(flagged)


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
        self.safety_checks = {c["id"]: c["safety_check"] for c in config["categories"] if c.get("safety_check")}
        self.safety = None if getattr(settings, "safety_model", "off") == "off" or not self.safety_checks \
            else SafetyChecker(settings, device, config)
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
        frames, thumbs, flagged_images = [], {}, {}
        width, radius = int(self.cfg.get("thumbnail_px", 112)), float(self.cfg.get("blur_radius", 7))
        try:
            batch_t, batch_img = [], []

            def flush():
                if not batch_img:
                    return
                all_scores = [frame_category_scores(p, self.cfg) for p in self._classify(batch_img)]
                self._verify(batch_img, all_scores)
                for t, img, scores in zip(batch_t, batch_img, all_scores):
                    if self.safety and any(scores.get(c, 0.0) > 0 for c in self.safety_checks):
                        flagged_images[len(frames)] = img     # kept for the safety model's second look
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
        out = {"interval": step, "model": self.s.visual_content_model, "frames": frames, "thumbs": thumbs}
        if self.safety and flagged_images:
            try:
                n = apply_safety(frames, flagged_images, self.safety_checks, self.safety,
                                 self.cfg.get("safety") or {}, int(getattr(self.s, "safety_max_frames", 120)))
                out["safety"] = {"model": self.s.safety_model, "frames_checked": n}
            except Exception as exc:   # gated model not accepted, no token, out of memory...: keep CLIP's scores
                print(f"Frame safety check skipped: {exc}", flush=True)
                out["safety"] = {"model": self.s.safety_model, "error": str(exc)[:300]}
            finally:
                self.safety.close()
            # drop thumbnails of frames that are no longer flagged
            for f in frames:
                if max(f["scores"].values(), default=0.0) < low:
                    thumbs.pop(str(f["t"]), None)
        return out
