#!/usr/bin/env python3
"""Analyse a video from the command line and write the JSON report.

    python cli.py speech.mp4 -o report.json --mode thorough
    python cli.py --text "Some sentence to test."
"""
from __future__ import annotations

import argparse
import json
import sys

from app.config import get_settings, load_taxonomy
from app.pipeline.analyzer import VideoAnalyzer


def main() -> int:
    ap = argparse.ArgumentParser(description="Detailed multimodal sentiment analysis of spoken video")
    ap.add_argument("video", nargs="?", help="video or audio file")
    ap.add_argument("-o", "--output", help="write JSON report here (default: stdout)")
    ap.add_argument("--mode", choices=["thorough", "fast"], default=None)
    ap.add_argument("--text", help="analyse raw text instead of a video")
    ap.add_argument("--speakers", type=int, default=0, help="number of speakers (default: detect automatically)")
    ap.add_argument("--language", default="auto", help="speech language code, e.g. ur, hi, pa, en (default: auto)")
    args = ap.parse_args()
    if not args.video and not args.text:
        ap.error("give a video file or --text")

    settings = get_settings()
    analyzer = VideoAnalyzer(settings, load_taxonomy(settings.categories_path))

    def progress(frac: float, stage: str) -> None:
        print(f"[{frac * 100:5.1f}%] {stage}", file=sys.stderr)

    if args.text:
        report = analyzer.analyze_text(args.text, mode=args.mode or "thorough")
    else:
        report = analyzer.analyze(args.video, mode=args.mode, progress=progress,
                                  num_speakers=args.speakers or None,
                                  language=None if args.language == "auto" else args.language)

    data = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(data)
        print(f"Report written to {args.output}", file=sys.stderr)
    else:
        print(data)
    print("\n" + report["overall"]["summary"], file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
