"""Long files in parts: where to cut them, and how to put the parts' results back together.

A long video or recording is cut at pauses into parts of about VSA_PART_SECONDS, each part reaching
a few seconds (VSA_PART_OVERLAP) past its cuts so no sentence is lost at the edge. The parts are
analysed side by side (app/chunked.py), then merged here:

  * every time is moved by its part's start, so a flag still points at the right second of the file;
  * the overlap is analysed twice, so each passage is kept once: from the part whose own stretch
    (between its two cuts) holds the passage's start, unless only the other part heard it whole;
  * each part names its speakers on its own ("Speaker 1" in one part can be "Speaker 2" in the next),
    so the parts' speakers are matched by voice (SpeechBrain ECAPA embeddings) across the whole file;
  * the risk score and every total are worked out again from the merged passages (fusion.build_report),
    never by averaging the parts' scores.

Pure Python + numpy: no models, so it is tested without downloads (tests/test_chunking.py).
"""
from __future__ import annotations

import math
import re
import subprocess
from dataclasses import asdict, dataclass

import numpy as np

EDGE = 0.5          # a passage this close to a part's inner edge may have been cut off mid-sentence


@dataclass
class Part:
    index: int
    start: float        # where the part's media begins in the full file (with the overlap before its cut)
    end: float          # where it ends (with the overlap after its cut)
    core_start: float   # the stretch this part answers for: from its first cut ...
    core_end: float     # ... to its second

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Part":
        return cls(int(d["index"]), float(d["start"]), float(d["end"]), float(d["core_start"]), float(d["core_end"]))

    @property
    def length(self) -> float:
        return self.end - self.start


# --------------------------------------------------------------------------
# Where to cut
# --------------------------------------------------------------------------
_SIL_START = re.compile(r"silence_start:\s*(-?[\d.]+)")
_SIL_END = re.compile(r"silence_end:\s*(-?[\d.]+)")


def parse_silences(log: str) -> list[tuple[float, float]]:
    """ffmpeg silencedetect output -> [(start, end)] of each pause."""
    out, start = [], None
    for line in (log or "").splitlines():
        m = _SIL_START.search(line)
        if m:
            start = max(0.0, float(m.group(1)))
            continue
        m = _SIL_END.search(line)
        if m and start is not None:
            end = float(m.group(1))
            if end > start:
                out.append((start, end))
            start = None
    return out


def detect_silences(path, noise_db: float = -35.0, min_silence: float = 0.4) -> list[tuple[float, float]]:
    """Pauses in the file's sound (ffmpeg decodes only the audio; a minute or two for a 2-hour file).
    No pauses found (or no ffmpeg) just means the cuts fall at the planned times."""
    try:
        res = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-vn",
                              "-af", f"silencedetect=noise={noise_db}dB:d={min_silence}", "-f", "null", "-"],
                             capture_output=True, text=True, check=False)
    except OSError:
        return []
    return parse_silences(res.stderr)


def count_parts(duration: float, part_seconds: float) -> int:
    return max(1, math.ceil(duration / max(1.0, part_seconds)))


def plan_parts(duration: float, silences: list[tuple[float, float]], part_seconds: float = 600.0,
               overlap: float = 5.0, search: float = 90.0) -> list[Part]:
    """Cut into equal-ish parts of at most part_seconds, each cut moved to the best pause near it
    (a longer pause closer to the planned time wins). Without a pause nearby, cut at the planned time."""
    duration = float(duration)
    n = count_parts(duration, part_seconds)
    if n == 1:
        return [Part(0, 0.0, duration, 0.0, duration)]
    step = duration / n
    window = min(search, step / 3)
    cuts = [0.0]
    for k in range(1, n):
        target = k * step
        best, best_score = target, -1.0
        for a, b in silences:
            mid = (a + b) / 2
            if abs(mid - target) > window or mid <= cuts[-1] + step / 2:
                continue
            score = min(b - a, 1.5) * (1.0 - 0.5 * abs(mid - target) / window)
            if score > best_score:
                best, best_score = mid, score
        cuts.append(round(best, 3))
    cuts.append(duration)
    return [Part(i, round(max(0.0, cuts[i] - overlap), 3), round(min(duration, cuts[i + 1] + overlap), 3),
                 cuts[i], cuts[i + 1]) for i in range(n)]


def assign(parts: list[Part], workers: int) -> list[list[Part]]:
    """Round-robin: worker 0 (the coordinating GPU) gets parts 0, w, 2w ...; worker 1 gets 1, w+1 ..."""
    workers = max(1, min(int(workers), len(parts)))
    return [parts[w::workers] for w in range(workers)]


def owner(t: float, parts: list[Part]) -> int:
    for p in parts:
        if p.core_start <= t < p.core_end:
            return p.index
    return parts[-1].index if t >= parts[-1].core_end else parts[0].index


# --------------------------------------------------------------------------
# Merging passages
# --------------------------------------------------------------------------
def _overlap(a: dict, b: dict) -> float:
    return max(0.0, min(a["end"], b["end"]) - max(a["start"], b["start"]))


def _dur(r: dict) -> float:
    return max(0.05, r["end"] - r["start"])


def merge_segments(part_records: list[list[dict]], parts: list[Part], edge: float = EDGE) -> list[dict]:
    """Move each part's passages to the file's clock and keep each passage once.

    Returns copies with start/end in file time, ids and context windows renumbered for the whole file,
    and "_part" (the part a passage came from, for matching speakers); merged_speakers() removes it."""
    last = parts[-1].index
    cands = []
    for p, recs in zip(parts, part_records):
        for r in recs or []:
            s, e = float(r["start"]), float(r["end"])
            rec = {**r, "start": round(s + p.start, 2), "end": round(e + p.start, 2), "_part": p.index}
            truncated = (p.index > 0 and s <= edge) or (p.index != last and e >= p.length - edge)
            owned = owner(rec["start"], parts) == p.index
            cands.append((rec, truncated, owned))

    kept = [(rec, tr) for rec, tr, owned in cands if owned]
    # A passage cut off at one part's edge, heard whole by the neighbouring part: keep the whole one.
    for rec, tr, owned in cands:
        if owned or tr:
            continue
        cut_off = [k for k in kept if k[1] and k[0]["_part"] != rec["_part"]
                   and _overlap(k[0], rec) >= 0.5 * _dur(k[0])]
        if not cut_off:
            continue
        kept = [k for k in kept if k[0]["_part"] == rec["_part"] or _overlap(k[0], rec) < 0.5 * _dur(k[0])]
        kept.append((rec, False))

    # Two parts can split the same sentence differently around a cut: where kept passages from two
    # parts still cover the same stretch, keep one (the one heard whole, else the earlier part's).
    kept.sort(key=lambda k: (k[0]["start"], k[0]["end"]))
    out: list[tuple[dict, bool]] = []
    for k in kept:
        prev = out[-1] if out else None
        if (prev and prev[0]["_part"] != k[0]["_part"]
                and _overlap(prev[0], k[0]) >= 0.5 * min(_dur(prev[0]), _dur(k[0]))):
            if prev[1] and not k[1]:
                out[-1] = k
            continue
        out.append(k)
    merged = [rec for rec, _ in out]
    # windows are numbered per part: give each part its own range, so two parts never share one
    base, offsets = 0, {}
    for p, recs in zip(parts, part_records):
        offsets[p.index] = base
        ws = [int(r["window"]) for r in recs or [] if isinstance(r.get("window"), int)]
        base += (max(ws) + 1) if ws else 0
    for i, rec in enumerate(merged):
        rec["id"] = i
        if isinstance(rec.get("window"), int):
            rec["window"] = rec["window"] + offsets[rec["_part"]]
    return merged


def merge_visual(part_visuals: list[dict | None], parts: list[Part]) -> dict | None:
    """Frame scores from each part on the file's clock; frames in an overlap are kept once."""
    frames, thumbs, interval, model, checked, errors = [], {}, 0.0, None, 0, []
    safety_model = None
    for p, vis in zip(parts, part_visuals):
        if not vis:
            continue
        interval = max(interval, float(vis.get("interval") or 0.0))
        model = model or vis.get("model")
        pthumbs = vis.get("thumbs") or {}
        for f in vis.get("frames") or []:
            t = round(float(f["t"]) + p.start, 2)
            if owner(t, parts) != p.index:
                continue
            frames.append({**f, "t": t})
            if str(f["t"]) in pthumbs:
                thumbs[str(t)] = pthumbs[str(f["t"])]
        if vis.get("safety"):
            safety_model = safety_model or vis["safety"].get("model")
            checked += int(vis["safety"].get("frames_checked") or 0)
            if vis["safety"].get("error"):
                errors.append(vis["safety"]["error"])
    if not frames:
        return None
    frames.sort(key=lambda f: f["t"])
    out = {"interval": interval or 2.0, "model": model, "frames": frames, "thumbs": thumbs}
    if safety_model:
        out["safety"] = {"model": safety_model, "frames_checked": checked, **({"error": errors[0]} if errors else {})}
    return out


# --------------------------------------------------------------------------
# Matching speakers across parts
# --------------------------------------------------------------------------
def speaker_clips(segments: list[dict], clip: float = 3.0, min_clip: float = 1.0,
                  max_clips: int = 40) -> dict[str, list[tuple[float, float]]]:
    """Up to max_clips stretches of a few seconds per speaker, spread over all their passages,
    to describe each voice for matching."""
    by: dict[str, list[tuple[float, float]]] = {}
    for seg in segments:
        spk = seg.get("speaker")
        if not spk:
            continue
        t, end = float(seg["start"]), float(seg["end"])
        while end - t >= min_clip:
            by.setdefault(spk, []).append((round(t, 3), round(min(end, t + clip), 3)))
            t += clip
    out = {}
    for spk, clips in by.items():
        if len(clips) > max_clips:
            idx = np.linspace(0, len(clips) - 1, max_clips).round().astype(int)
            clips = [clips[i] for i in sorted(set(idx.tolist()))]
        out[spk] = clips
    return out


def voice_signature(embeddings) -> list[float]:
    """Mean direction of a speaker's clip embeddings (unit length)."""
    e = np.asarray(embeddings, dtype=float)
    e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
    c = e.mean(axis=0)
    c = c / (np.linalg.norm(c) + 1e-9)
    return [round(float(x), 5) for x in c]


def match_speakers(signatures: list[dict], threshold: float = 0.55,
                   num_speakers: int | None = None) -> dict[tuple[int, str], int]:
    """signatures[i] = {local speaker: {"embedding": [...], "seconds": s}} for part i.

    Returns {(part, local speaker): global id}. Voices closer than `threshold` (cosine distance) are
    joined, closest first; two speakers of the same part are never joined, since that part already
    heard them as different people. With num_speakers set (the uploader's count), joining goes on
    until that many are left, and the same-part rule gives way only when nothing else is left to join."""
    items = []
    for p, sig in enumerate(signatures):
        for label, v in (sig or {}).items():
            emb = np.asarray((v or {}).get("embedding") or [], dtype=float)
            items.append((p, label, emb if emb.size and np.linalg.norm(emb) > 0 else None,
                          max(0.1, float((v or {}).get("seconds") or 1.0))))
    clusters = []
    for i, (p, label, emb, secs) in enumerate(items):
        vec = None if emb is None else emb / np.linalg.norm(emb) * secs
        clusters.append({"members": [i], "parts": {p}, "vec": vec})

    def sim(a, b) -> float:
        if a["vec"] is None or b["vec"] is None:
            return -2.0
        va, vb = a["vec"], b["vec"]
        return float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-9))

    def best_pair(need_disjoint: bool, min_sim: float):
        best, pair = None, None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                a, b = clusters[i], clusters[j]
                if need_disjoint and a["parts"] & b["parts"]:
                    continue
                s = sim(a, b)
                if s >= min_sim and (best is None or s > best):
                    best, pair = s, (i, j)
        return pair

    def join(i, j):
        a, b = clusters[i], clusters[j]
        vec = a["vec"] + b["vec"] if a["vec"] is not None and b["vec"] is not None else (a["vec"] if a["vec"] is not None else b["vec"])
        clusters[i] = {"members": a["members"] + b["members"], "parts": a["parts"] | b["parts"], "vec": vec}
        del clusters[j]

    while True:
        pair = best_pair(True, 1.0 - threshold)
        if pair is None:
            break
        join(*pair)
    if num_speakers:
        while len(clusters) > num_speakers:
            pair = best_pair(True, -1.5) or best_pair(False, -1.5)
            if pair is None:
                break
            join(*pair)

    out = {}
    for cid, c in enumerate(clusters):
        for m in c["members"]:
            p, label, _, _ = items[m]
            out[(p, label)] = cid
    return out


def merged_speakers(records: list[dict], mapping: dict[tuple[int, str], int]) -> list[dict]:
    """Give each passage its whole-file speaker ("Speaker 1", "Speaker 2" ... by first appearance)
    and drop the "_part" marker. A speaker the matching didn't see stays separate."""
    names: dict = {}
    extra = max(mapping.values(), default=-1) + 1
    for rec in records:
        part = rec.pop("_part", None)
        spk = rec.get("speaker")
        if not spk:
            continue
        key = mapping.get((part, spk))
        if key is None:
            key = mapping[(part, spk)] = extra
            extra += 1
        if key not in names:
            names[key] = f"Speaker {len(names) + 1}"
        rec["speaker"] = names[key]
    return records
