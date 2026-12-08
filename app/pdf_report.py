"""PDF summary of a Spectra report: something a client can keep and attach (e.g. a Fiverr delivery).

Covers the risk score and summary, the flagged categories, the key moments with timestamps,
speakers, and the English transcript. The online report stays the full, interactive version.
"""
from __future__ import annotations

import io
import time
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

INK, MUTED, LINE, ACCENT = colors.HexColor("#1b1b1f"), colors.HexColor("#6a6a73"), colors.HexColor("#e2e0da"), colors.HexColor("#4f46e5")
LEVEL = {"high": colors.HexColor("#d4313d"), "medium": colors.HexColor("#e3a32c"), "low": colors.HexColor("#5b8def"),
         "none": colors.HexColor("#9a9aa6")}
GROUP_ORDER = ["visual", "hate", "harm", "rhetoric", "institutions", "prosocial", "context"]


def _fonts() -> tuple[str, str]:
    """DejaVu covers far more characters than Helvetica (names, punctuation); fall back if missing."""
    base = Path("/usr/share/fonts/truetype/dejavu")
    try:
        if "DejaVu" not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont("DejaVu", str(base / "DejaVuSans.ttf")))
            pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(base / "DejaVuSans-Bold.ttf")))
            pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold", italic="DejaVu", boldItalic="DejaVu-Bold")
        return "DejaVu", "DejaVu-Bold"
    except Exception:
        return "Helvetica", "Helvetica-Bold"


def _t(s) -> str:
    """Escape for reportlab's mini-markup; drop characters the font can't draw (e.g. Urdu script)."""
    s = str(s if s is not None else "")
    s = "".join(ch if ord(ch) < 0x0590 or 0x2000 <= ord(ch) < 0x2100 else "" for ch in s)
    return escape(s)


def _time(t) -> str:
    t = max(0, int(round(float(t or 0))))
    return f"{t // 60:02d}:{t % 60:02d}"


def build_pdf(report: dict, title: str | None = None, recipient: str | None = None, transcript_only: bool = False,
              analysis_only: bool = False, public_sample: bool = False) -> bytes:
    regular, bold = _fonts()
    ss = getSampleStyleSheet()
    P = lambda name, **kw: ParagraphStyle(name, parent=ss["Normal"], **{"fontName": regular, "textColor": INK, "alignment": TA_LEFT, **kw})
    body, small = P("b", fontSize=9.5, leading=13.5), P("s", fontSize=8, leading=11, textColor=MUTED)
    h1 = P("h1", fontName=bold, fontSize=17, leading=21, spaceAfter=4)
    h2 = P("h2", fontName=bold, fontSize=12, leading=16, spaceBefore=12, spaceAfter=6)
    cell, cellb = P("c", fontSize=8.5, leading=11.5), P("cb", fontName=bold, fontSize=8.5, leading=11.5)

    meta, o = report.get("meta") or {}, report.get("overall") or {}
    profiles = meta.get("speaker_profiles") or {}
    from .pipeline.verify import GENRES, ROLES
    from .pipeline.transcribe import language_name
    name_of = lambda sid: (profiles.get(sid) or {}).get("name") or sid
    role_of = lambda sid: ROLES.get((profiles.get(sid) or {}).get("role") or "", "")
    segs = report.get("segments") or []
    title = title or meta.get("filename") or "Analysis report"
    transcript_only = transcript_only or meta.get("report_kind") == "transcript"
    story = [Paragraph("SPECTRA · TRANSCRIPT" if transcript_only else "SPECTRA · ANALYSIS REPORT", small), Spacer(1, 3), Paragraph(_t(title), h1)]
    bits = [f"Length {_time(meta.get('duration'))}" if meta.get("duration") else None,
            f"Language: {language_name(meta.get('language'))}" + (" (translated to English)" if meta.get("translated") else "") if meta.get("language") else None,
            f"Speakers: {len(o.get('speakers') or [])}" if o.get("speakers") else None,
            f"Type: {GENRES[meta['genre']][0]}" if meta.get("genre") in GENRES and meta.get("genre") != "auto" else None,
            f"Generated {time.strftime('%d %b %Y')}"]
    story.append(Paragraph(_t(" · ".join(b for b in bits if b)), small))
    if recipient:
        story.append(Paragraph(f"Prepared for <b>{_t(recipient)}</b>. Confidential: not to be copied or shared without permission.", small))
    if transcript_only:
        _transcript(story, segs, o, name_of, h2, body, small, tags=False)
        return _build(story, title, recipient, regular, transcript_only=True, public_sample=public_sample)

    # risk + summary
    level = o.get("risk_level") or "none"
    risk = Table([[Paragraph(f"<font size=24><b>{_t(o.get('risk_score', 0))}</b></font><br/><font size=8 color='#6a6a73'>RISK SCORE / 100</font>", body),
                   Paragraph(f"<b>{_t(level.capitalize())}</b><br/>{_t(o.get('summary', ''))}", body)]],
                 colWidths=[32 * mm, None])
    risk.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBEFORE", (0, 0), (0, 0), 3, LEVEL.get(level, MUTED)),
                              ("LEFTPADDING", (0, 0), (0, 0), 8), ("BOX", (0, 0), (-1, -1), 0.5, LINE),
                              ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    story += [Spacer(1, 10), risk]

    # flagged categories
    cats = [c for c in (o.get("categories") or []) if c.get("peak", 0) >= 0.35 and c.get("group") not in ("prosocial", "context")
            and not c.get("dismissed")]
    cats.sort(key=lambda c: (GROUP_ORDER.index(c["group"]) if c.get("group") in GROUP_ORDER else 99, -c.get("peak", 0)))
    story.append(Paragraph("What was flagged", h2))
    if cats:
        rows = [[Paragraph("Category", cellb), Paragraph("Group", cellb), Paragraph("Level", cellb), Paragraph("Peak", cellb), Paragraph("Moments", cellb)]]
        for c in cats:
            note = " (informational)" if c.get("group") == "institutions" else ""
            rows.append([Paragraph(_t(c.get("label")), cell), Paragraph(_t((c.get("group_label") or c.get("group", "")) + note), cell),
                         Paragraph(f"<font color='{LEVEL.get(c.get('severity'), MUTED).hexval()}'><b>{_t(c.get('severity', ''))}</b></font>", cell),
                         Paragraph(f"{c.get('peak', 0):.2f}", cell), Paragraph(_t(c.get("flagged_segments", 0)), cell)])
        t = Table(rows, colWidths=[55 * mm, 45 * mm, 20 * mm, 16 * mm, None], repeatRows=1)
        t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#efeee9"))]))
        story.append(t)
    else:
        story.append(Paragraph("Nothing scored above the low threshold in any concern category.", body))
    dismissed = [c["label"] for c in (o.get("categories") or []) if c.get("dismissed")]
    if dismissed:
        story.append(Paragraph(_t("Checked by the reviewer and not present: " + ", ".join(dismissed) + "."), small))

    # key moments
    # one entry per moment, listing every category it was flagged for
    moments: dict[tuple, dict] = {}
    for c in cats[:10]:
        for e in (c.get("evidence") or [])[:3]:
            if e.get("visual"):
                continue
            m = moments.setdefault((round(float(e.get("start") or 0), 1), e.get("text")), {"e": e, "cats": []})
            m["cats"].append(f"{c.get('label')} {e.get('score', 0):.2f}")
    moments = sorted(moments.values(), key=lambda m: float(m["e"].get("start") or 0))[:15]
    visual = [c for c in cats if c.get("group") == "visual" and c.get("intervals")]
    if moments or visual:
        story.append(Paragraph("Key moments", h2))
        for m in moments:
            e = m["e"]
            who = f" · {_t(name_of(e.get('speaker')))}" if e.get("speaker") else ""
            quoted = {"quoted": " · quoting others", "possibly_quoted": " · possibly quoting"}.get(e.get("attribution"), "")
            story.append(KeepTogether([
                Paragraph(f"<b>{_time(e.get('start'))}</b>{who}{_t(quoted)} · {_t(', '.join(m['cats']))}", small),
                Paragraph(f"“{_t(e.get('text'))}”", body), Spacer(1, 5)]))
        for c in visual:
            spans = ", ".join(i.get("time", "") for i in c.get("intervals", []))
            story.append(Paragraph(f"<b>{_t(c.get('label'))}</b> seen at {_t(spans)}", body))

    # speakers
    spk = o.get("speakers") or []
    if len(spk) > 1:
        story.append(Paragraph("Speakers", h2))
        rows = [[Paragraph(h, cellb) for h in ("Speaker", "Share of speech", "Risk", "Main concerns")]]
        for s in spk:
            tops = ", ".join(c["label"] for c in (s.get("top_categories") or []) if c.get("peak", 0) >= 0.35)[:120] or "none"
            label = name_of(s.get("id")) + (f" ({role_of(s.get('id'))})" if role_of(s.get("id")) else "")
            rows.append([Paragraph(_t(label), cell), Paragraph(f"{round(100 * (s.get('share') or 0))}%", cell),
                         Paragraph(f"{_t(s.get('risk_score'))} ({_t(s.get('risk_level'))})", cell), Paragraph(_t(tops), cell)])
        t = Table(rows, colWidths=[30 * mm, 28 * mm, 25 * mm, None], repeatRows=1)
        t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#efeee9"))]))
        story.append(t)

    # emotions
    fused = (o.get("emotions") or {}).get("fused") or {}
    if fused:
        top = sorted(fused.items(), key=lambda kv: -kv[1])[:4]
        story.append(Paragraph("Emotion and tone", h2))
        story.append(Paragraph(_t(", ".join(f"{k} {round(v * 100)}%" for k, v in top)) + " (words, voice and face combined).", body))

    if not (analysis_only or meta.get("report_kind") == "analysis"):
        _transcript(story, segs, o, name_of, h2, body, small, tags=True)
    return _build(story, title, recipient, regular, public_sample=public_sample)


def _transcript(story, segs, o, name_of, h2, body, small, tags: bool) -> None:
    if not segs:
        return
    spk = o.get("speakers") or []
    story.append(Paragraph("Transcript (English)", h2))
    labels = {c["id"]: c["label"] for c in (o.get("categories") or []) if c.get("group") not in ("prosocial", "context")}
    for s in segs:
        found = sorted(((labels[k], v) for k, v in (s.get("categories") or {}).items() if k in labels and v >= 0.55),
                       key=lambda kv: -kv[1])[:3] if tags else []
        tag = f" <font color='#d4313d' size=7.5>[{_t(', '.join(l for l, _ in found))}]</font>" if found else ""
        who = f"<b>{_t(name_of(s.get('speaker')))}</b> " if s.get("speaker") and len(spk) > 1 else ""
        story.append(Paragraph(f"<font color='#6a6a73'>{_time(s.get('start'))}</font>  {who}{_t(s.get('text'))}{tag}", body))
    if any(s.get("original_text") for s in segs):
        story.append(Spacer(1, 4))
        story.append(Paragraph("The original-language text, and search across the whole recording, are in the online report.", small))


def _build(story, title, recipient, regular, transcript_only: bool = False, public_sample: bool = False) -> bytes:
    note = ("Machine transcript and translation, checked by a person" if transcript_only
            else "Machine-learning estimates for human review, not verdicts")
    who = "Public sample" if public_sample else ("Confidential, prepared for " + recipient if recipient else "Confidential")
    foot = f"Spectra · {who} · {note}"

    def on_page(canvas, doc):
        canvas.saveState()
        canvas.setFont(regular, 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(18 * mm, 10 * mm, foot[:140])
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=18 * mm,
                      title=title, author="Spectra").build(story, onFirstPage=on_page, onLaterPages=on_page)
    return buf.getvalue()
