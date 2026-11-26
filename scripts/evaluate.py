"""How accurate are Spectra's flags? Reads the labels exported from the dashboard.

    python scripts/evaluate.py spectra-labels-20261126.jsonl [more.jsonl ...]

For every category with labelled moments it prints:
  labelled     moments you marked Correct or False flag
  first stage  precision of the first-stage models alone (share of their flags that were correct)
  after check  precision after the second check (flags it rejected are dropped)
  caught       false flags the second check correctly rejected
  lost         correct flags the second check wrongly rejected
Precision only: moments Spectra never flagged can't be labelled yet, so missed flags (recall) aren't measured.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict

FLAG = 0.55


def load(paths):
    rows = {}
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    rows[(r.get("file"), r.get("job_id"), r["segment_id"], r["category"])] = r   # newest export wins
    return [r for r in rows.values() if r.get("label") in ("correct", "false")]


def pct(a, b):
    return f"{100 * a / b:5.0f}%" if b else "    –"


def main(paths):
    rows = load(paths)
    if not rows:
        print("No labelled moments yet: mark flags Correct / False flag in the dashboard, then export again.")
        return
    stats = defaultdict(lambda: defaultdict(int))
    for r in rows:
        s = stats[r["category_label"]]
        good = r["label"] == "correct"
        s["n"] += 1
        flagged = (r.get("first_stage_score") or 0) >= FLAG
        if flagged:
            s["flags"] += 1
            s["flags_ok"] += good
            if r.get("second_check_keep") is not False:
                s["kept"] += 1
                s["kept_ok"] += good
        if r.get("second_check_keep") is False:
            s["caught" if not good else "lost"] += 1
    head = f"{'Category':34} {'labelled':>8} {'first stage':>12} {'after check':>12} {'caught':>7} {'lost':>5}"
    print(head + "\n" + "-" * len(head))
    tot = defaultdict(int)
    for name, s in sorted(stats.items(), key=lambda kv: -kv[1]["n"]):
        print(f"{name[:34]:34} {s['n']:8} {pct(s['flags_ok'], s['flags']):>12} {pct(s['kept_ok'], s['kept']):>12} "
              f"{s['caught']:7} {s['lost']:5}")
        for k, v in s.items():
            tot[k] += v
    print("-" * len(head))
    print(f"{'All categories':34} {tot['n']:8} {pct(tot['flags_ok'], tot['flags']):>12} {pct(tot['kept_ok'], tot['kept']):>12} "
          f"{tot['caught']:7} {tot['lost']:5}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
