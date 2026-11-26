"""Second-check worker: runs one chat model in its own Python, so it can use a newer transformers.

    python -m app.pipeline.verify_worker <model repo>

Reads one JSON request per line on stdin ({"messages": [...], "max_new_tokens": n}) and answers one
JSON line on stdout ({"raw": "..."} or {"error": "..."}). Everything else goes to stderr.
"""
from __future__ import annotations

import json
import sys


def main(model_name: str) -> None:
    out = sys.stdout
    sys.stdout = sys.stderr            # library chatter must not reach the reply channel
    from app.pipeline.verify import LocalModel

    model = LocalModel(model_name, "cuda" if _cuda() else "cpu")
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            reply = {"raw": model.generate(req["messages"], int(req.get("max_new_tokens", 300)))}
        except Exception as exc:       # report and keep serving
            reply = {"error": f"{type(exc).__name__}: {exc}"}
        out.write(json.dumps(reply, ensure_ascii=False) + "\n")
        out.flush()


def _cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
