"""A long file analysed in parts on several GPUs at once, then merged into one report.

The GPU running the job (Worker in deploy/modal_app.py) finds the pauses, plans the parts, hands
shares of them to up to `workers - 1` helper GPUs (PartWorker), analyses its own share meanwhile,
waits for the helpers and merges everything (app/pipeline/chunking.py). The second check of flagged
passages then runs once, over the merged report, exactly as for a short file.

A 2-hour file then takes about as long as one part (plus cutting and merging), and costs about the
same GPU time as one pass, since Modal bills GPU seconds, not containers.

Modal itself is passed in (spawn), so this is tested without it.
"""
from __future__ import annotations

import tempfile
import time
from pathlib import Path
import subprocess
from typing import Callable

from .pipeline import fusion
from .pipeline.chunking import (Part, assign, count_parts, detect_silences, match_speakers, merge_segments,
                                merge_visual, merged_speakers, plan_parts)

Progress = Callable[[float, str], None]


def progress_key(job_id: str, worker: int) -> str:
    """Where helper `worker` reports how far it is (in the shared job-state store, next to the job)."""
    return f"{job_id}.part{worker}"


def should_split(duration: float, settings, workers: int) -> bool:
    limit = float(getattr(settings, "split_longer_than", 0) or 0)
    return (workers > 1 and limit > 0 and duration > limit
            and count_parts(duration, float(settings.part_seconds)) > 1)


def cut_part(src: Path, part: Part, out_dir: Path, has_video: bool) -> Path:
    """The part's stretch of the file, timed exactly (re-encoded, not copied: a copy can only start at a
    keyframe, which would shift every time in the part by up to several seconds). Video is scaled down
    to at most 1280 px wide, which is more than the face and frame models look at; the sound is kept
    as 16 kHz mono PCM, which is what the speech models read anyway."""
    out = out_dir / f"part{part.index:03d}.{'mkv' if has_video else 'wav'}"
    cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{part.start:.3f}", "-i", str(src),
           "-t", f"{part.length:.3f}"]
    if has_video:
        cmd += ["-map", "0:v:0", "-map", "0:a:0?", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
                "-vf", "scale='trunc(min(1280,iw)/2)*2':-2", "-pix_fmt", "yuv420p",
                "-c:a", "pcm_s16le", "-ar", "16000", "-ac", "1"]
    else:
        cmd += ["-vn", "-c:a", "pcm_s16le", "-ar", "16000", "-ac", "1"]
    res = subprocess.run(cmd + [str(out)], capture_output=True, text=True, check=False)
    if res.returncode != 0 or not out.exists():
        raise RuntimeError(f"Couldn't cut part {part.index + 1} of the file: {res.stderr.strip()[:300]}")
    return out


def analyze_parts(analyzer, src: Path, parts: list[Part], *, has_video: bool, mode: str | None,
                  language: str | None, genre: str | None, filename: str | None, progress: Progress,
                  workdir: Path) -> list[dict]:
    """Analyse some parts of a long file, one after another, on this GPU. Each part's report keeps
    its own clock (0 = the part's start) and its speakers' voice signatures; no second check yet."""
    out = []
    for n, part in enumerate(parts):
        def p(f: float, stage: str, n=n, part=part) -> None:
            progress((n + max(0.0, min(1.0, f))) / len(parts), f"part {part.index + 1} · {stage}")

        p(0.0, "Cutting the part")
        media = cut_part(src, part, workdir, has_video)
        try:
            # num_speakers is left out on purpose: a part may hold only some of the speakers.
            # The uploader's count is applied when the parts' speakers are matched up.
            report = analyzer.analyze(media, mode=mode, filename=filename, progress=p, num_speakers=None,
                                      language=language, genre=genre, second_check=False,
                                      speaker_signatures=True)
        finally:
            media.unlink(missing_ok=True)
        out.append({"index": part.index, "report": report})
    return out


def _not_ready(exc: Exception) -> bool:
    """A helper's call that hasn't finished yet (Python's or Modal's TimeoutError)."""
    return isinstance(exc, TimeoutError) or type(exc).__name__ == "TimeoutError"


def analyze_in_parts(analyzer, path: Path, info: dict, *, spec: dict, workers: int,
                     spawn: Callable[[dict], object], progress: Progress,
                     helper_progress: Callable[[], list[float]] | None = None,
                     commit: Callable[[], None] | None = None) -> dict:
    """Plan, fan out, analyse this GPU's share, wait for the helpers, merge.

    spawn(task) starts a helper GPU on task["parts"] and returns a handle with .get(timeout=...)
    (raising TimeoutError while it works) and .cancel(). helper_progress() returns how far each
    helper is (0..1), in the order they were spawned."""
    s = analyzer.s
    t0 = time.time()
    progress(0.02, "Finding pauses to split the file into parts")
    parts = plan_parts(info["duration"], detect_silences(path), float(s.part_seconds), float(s.part_overlap))
    shares = assign(parts, workers)
    base = {"job_id": spec.get("job_id"), "path": str(path), "has_video": bool(info.get("has_video")),
            "mode": spec.get("mode") or "thorough", "language": spec.get("language"),
            "genre": spec.get("genre"), "filename": spec.get("filename")}
    if commit:
        commit()                      # helpers read the file from the shared volume
    total, gpus = len(parts), len(shares)
    own = {"frac": 0.0}

    def overall(stage: str) -> None:
        helpers = list(helper_progress() if helper_progress else [])
        helpers += [0.0] * (len(shares) - 1 - len(helpers))
        done = own["frac"] * len(shares[0]) + sum(min(1.0, f) * len(sh) for f, sh in zip(helpers, shares[1:]))
        progress(0.05 + 0.8 * done / total, f"Analysing in {total} parts on {gpus} GPUs · {stage}")

    def mine(f: float, stage: str) -> None:
        own["frac"] = f
        overall(stage)

    handles: list = []
    try:
        for w, share in enumerate(shares[1:], start=1):
            handles.append(spawn({**base, "worker": w, "parts": [p.as_dict() for p in share]}))
        with tempfile.TemporaryDirectory() as tmp:
            results = analyze_parts(analyzer, path, shares[0], has_video=base["has_video"], mode=base["mode"],
                                    language=base["language"], genre=base["genre"], filename=base["filename"],
                                    progress=mine, workdir=Path(tmp))
        own["frac"] = 1.0
        for h in handles:
            while True:
                try:
                    results.extend(h.get(timeout=3))
                    break
                except Exception as exc:
                    if not _not_ready(exc):
                        raise
                    overall("waiting for the other GPUs")       # also notices the Stop button
    except BaseException:
        for h in handles:
            try:
                h.cancel()
            except Exception:
                pass
        raise
    return merge_reports(analyzer, results, parts, info=info, spec=spec, gpus=gpus, started=t0,
                         progress=lambda f, st: progress(0.86 + 0.13 * f, st))


def merged_meta(reports: list[dict], parts: list[Part], info: dict, spec: dict, gpus: int, settings) -> dict:
    metas = [r.get("meta") or {} for r in reports]
    first = metas[0]
    weight: dict[str, float] = {}
    for p, m in zip(parts, metas):
        if m.get("language"):
            weight[m["language"]] = weight.get(m["language"], 0.0) + (p.core_end - p.core_start)
    language = max(weight, key=weight.get) if weight else first.get("language")
    prob = max((float(m.get("language_probability") or 0) for m in metas if m.get("language") == language), default=0.0)
    modalities: dict[str, bool] = {}
    for m in metas:
        for k, v in (m.get("modalities") or {}).items():
            modalities[k] = modalities.get(k, False) or bool(v)
    skipped = []
    for m in metas:
        for x in m.get("skipped") or []:
            if x not in skipped:
                skipped.append(x)
    seps = [m.get("speaker_separation") or "off" for m in metas]
    separation = next((x for x in seps if x != "off" and not str(x).startswith("failed")), seps[0])
    failed = [i + 1 for i, x in enumerate(seps) if str(x).startswith("failed")]
    meta = {k: v for k, v in first.items()
            if k not in ("speaker_signatures", "processing_seconds", "second_check", "skipped", "genre")}
    meta.update({
        "filename": spec.get("filename") or first.get("filename"),
        "duration": round(float(info["duration"]), 2),
        "language": language,
        "language_probability": prob,
        "language_source": "chosen" if all(m.get("language_source") == "chosen" for m in metas) else "detected",
        "translated": any(m.get("translated") for m in metas),
        "mode": spec.get("mode") or first.get("mode"),
        "has_video": bool(info.get("has_video")),
        "modalities": modalities,
        "speaker_separation": separation,
        "parts": {
            "count": len(parts), "gpus": gpus, "overlap_seconds": float(settings.part_overlap),
            "cuts": [round(p.core_end, 2) for p in parts[:-1]],
            "languages": [m.get("language") for m in metas],
            "speakers_matched_by_voice": any(m.get("speaker_signatures") for m in metas),
            **({"speaker_separation_failed_in": failed} if failed else {}),
        },
    })
    genre = spec.get("genre")
    if genre and genre != "auto":
        meta["genre"] = genre
    if skipped:
        meta["skipped"] = skipped
    return meta


def merge_reports(analyzer, results: list[dict], parts: list[Part], *, info: dict, spec: dict, gpus: int,
                  started: float, progress: Progress | None = None) -> dict:
    """The parts' reports -> one report for the whole file, scored from the merged passages."""
    p = progress or (lambda *_: None)
    s, tax = analyzer.s, analyzer.tax
    by_index = {int(r["index"]): r["report"] for r in results}
    missing = [x.index + 1 for x in parts if x.index not in by_index]
    if missing:
        raise RuntimeError(f"Parts {missing} of the file came back without a result")
    reports = [by_index[x.index] for x in parts]
    p(0.0, "Putting the parts together")
    records = merge_segments([r.get("segments") or [] for r in reports], parts)
    mapping = match_speakers([(r.get("meta") or {}).get("speaker_signatures") or {} for r in reports],
                             float(getattr(s, "speaker_match_threshold", 0.55)),
                             int(spec.get("num_speakers") or s.num_speakers or 0) or None)
    merged_speakers(records, dict(mapping))
    visual = merge_visual([r.get("visual") for r in reports], parts)
    meta = merged_meta(reports, parts, info, spec, gpus, s)
    report = fusion.build_report(meta, records, tax.categories, tax.groups, tax.scoring,
                                 visual=visual, visual_cfg=analyzer.visual_cfg)
    if s.enable_verify and records:
        report = analyzer.review_report(report, progress=lambda f, st: p(0.05 + 0.93 * f, st))
    report["meta"]["processing_seconds"] = round(time.time() - started, 1)
    p(1.0, "Done")
    return report
