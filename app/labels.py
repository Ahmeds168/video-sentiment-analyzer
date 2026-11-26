"""Collect reviewer labels and second-check verdicts from saved reports, as a test set.

Each row is one flagged (or labelled) moment and category:
first-stage score -> second-check verdict -> human label. scripts/evaluate.py reads these rows.
"""
from __future__ import annotations

import json
from pathlib import Path

from .pipeline import fusion


def _rows_for(report: dict, categories, s, source: str) -> list[dict]:
    meta = report.get("meta") or {}
    by_id = {c.id: c for c in categories}
    rows = []
    for seg in report.get("segments") or []:
        labels = seg.get("labels") or {}
        verdicts = (seg.get("review") or {}).get("verdicts") or {}
        cids = [c for c in dict.fromkeys([*labels, *verdicts]) if c in by_id]
        if not cids:
            continue
        first = {}
        if seg.get("zero_shot") is not None:
            # what the first-stage models alone would score, without the second check or labels
            forced = {"quoted": 1.0, "own": 0.0}.get(seg.get("attribution")) if seg.get("attribution_source") == "reviewer" else None
            context = seg.get("context") or seg["text"]
            first = fusion.score_categories(
                context, seg.get("signals") or {}, fusion._with_renamed(seg["zero_shot"]), categories, s,
                reported_override=forced, quote_cue=fusion.quote_strength(context, seg["text"], seg.get("original_text")))
        for cid in cids:
            v = verdicts.get(cid) or {}
            rows.append({
                "source": source, "file": meta.get("filename"), "job_id": meta.get("job_id"),
                "segment_id": seg["id"], "time": fusion.fmt_time(seg["start"]), "speaker": seg.get("speaker"),
                "category": cid, "category_label": by_id[cid].label, "group": by_id[cid].group,
                "text": seg["text"], "original_text": seg.get("original_text"), "context": seg.get("context"),
                "first_stage_score": first.get(cid), "final_score": seg.get("categories", {}).get(cid),
                "second_check_keep": v.get("keep"), "second_check_reason": v.get("reason"),
                "speaker_view": (seg.get("review") or {}).get("speaker_view"),
                "label": labels.get(cid),                       # correct | false | None (not labelled yet)
                "attribution": seg.get("attribution"), "attribution_source": seg.get("attribution_source"),
                "language": meta.get("language"),
                "zero_shot_model": (meta.get("models") or {}).get("zero_shot"),
                "second_check_model": (meta.get("second_check") or {}).get("model"),
            })
    return rows


def collect(results_dir: Path, categories, s) -> list[dict]:
    rows = []
    for f in sorted(Path(results_dir).glob("*.json")):
        try:
            report = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        rows.extend(_rows_for(report, categories, s, f.stem))
    return rows
