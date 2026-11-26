"""Which second-check model agrees with your labels most often?

    python scripts/compare_models.py spectra-labels-*.jsonl --models qwen2.5-7b qwen3.5-9b gemma4-e4b

Runs every labelled moment (Correct / False flag) through each model with the same prompt Spectra
uses, and prints per model:
  agreement   share of moments where the model's keep/reject matches your label
  caught      false flags it rejected (good)
  lost        correct flags it rejected (bad: real problems would be hidden)
  unreadable  replies that weren't valid JSON
  sec/moment  speed on this machine
It also writes compare-results.csv with every answer, so you can read the reasons.
Needs a GPU. Models are loaded one at a time and freed before the next.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import load_taxonomy  # noqa: E402
from app.pipeline import verify  # noqa: E402


def load_rows(paths):
    rows = {}
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows[(r.get("file"), r.get("job_id"), r["segment_id"], r["category"])] = r
    return [r for r in rows.values() if r.get("label") in ("correct", "false") and r.get("passage")]


def main(argv=None, model_factory=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels", nargs="+", help="label files from 'Download my flag labels'")
    ap.add_argument("--models", nargs="+", default=["qwen2.5-7b", "qwen3.5-9b", "gemma4-e4b"],
                    help=f"presets ({', '.join(verify.PRESETS)}) or Hugging Face repo ids")
    ap.add_argument("--limit", type=int, default=0, help="only the first N moments (quick test)")
    ap.add_argument("--out", default="compare-results.csv")
    args = ap.parse_args(argv)

    rows = load_rows(args.labels)
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        print("No labelled moments with passage text. Label flags in Spectra (✓ Correct / ✗ False flag), "
              "then use 'Download my flag labels' again: older exports lack the passage text.")
        return 1
    tax = load_taxonomy()
    cats = {c.id: c for c in tax.categories}
    print(f"{len(rows)} labelled moments · {sum(r['label'] == 'false' for r in rows)} false flags\n")

    results, summary = [], []
    for name in args.models:
        model_id = verify.resolve_model(name)
        print(f"== {model_id}", flush=True)
        model = model_factory(model_id) if model_factory else verify.LocalModel(model_id, _device())
        agree = caught = lost = unreadable = 0
        t0 = time.time()
        for i, r in enumerate(rows, 1):
            c = cats.get(r["category"])
            if c is None:
                continue
            msgs = verify.build_prompt(r["passage"], r.get("before") or [], r.get("after") or [],
                                       [{"id": c.id, "label": c.label, "description": c.hypotheses[0] if c.hypotheses else c.label}])
            try:
                raw = model.generate(msgs, 120)
            except Exception as exc:
                raw = f"ERROR {exc}"
            res = verify.parse_response(raw, [c.id])
            keep = None if res is None else res["verdicts"][c.id]["keep"]
            truth = r["label"] == "correct"
            if keep is None:
                unreadable += 1
            else:
                agree += keep == truth
                caught += (not keep) and not truth
                lost += (not keep) and truth
            results.append({"model": model_id, "file": r.get("file"), "time": r.get("time"), "category": c.label,
                            "label": r["label"], "model_keep": keep,
                            "model_reason": None if res is None else res["verdicts"][c.id]["reason"],
                            "speaker_view": None if res is None else res["speaker_view"], "text": r["text"]})
            if i % 10 == 0:
                print(f"   {i}/{len(rows)}", flush=True)
        secs = (time.time() - t0) / max(1, len(rows))
        if hasattr(model, "close"):
            model.close()
        summary.append((model_id, agree, caught, lost, unreadable, secs))

    n = len(rows)
    false_n = sum(r["label"] == "false" for r in rows)
    true_n = n - false_n
    head = f"{'Model':42} {'agreement':>9} {'caught':>9} {'lost':>9} {'unreadable':>10} {'sec/moment':>10}"
    print("\n" + head + "\n" + "-" * len(head))
    for model_id, agree, caught, lost, unreadable, secs in summary:
        print(f"{model_id[:42]:42} {100 * agree / n:8.0f}% {caught:4}/{false_n:<4} {lost:4}/{true_n:<4} {unreadable:10} {secs:10.1f}")
    print("\ncaught = false flags it cleared (higher is better) · lost = real flags it cleared (lower is better)")
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0].keys()) if results else ["model"])
        w.writeheader()
        w.writerows(results)
    print(f"Every answer with its reason: {args.out}")
    return 0


def _device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


if __name__ == "__main__":
    sys.exit(main())
