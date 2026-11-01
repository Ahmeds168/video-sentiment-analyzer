"""Speaker-turn logic (pure Python + numpy, no model imports).

The diarizer gives us *turns* - (start, end, speaker) intervals. This module
assigns every transcribed word to a speaker and splits transcript segments
wherever the speaker changes, so each analysed segment belongs to one person.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .transcribe import Segment, Word, merge_short


@dataclass
class Turn:
    start: float
    end: float
    speaker: str


# --------------------------------------------------------------------------
# Window labels -> turns (embedding backend)
# --------------------------------------------------------------------------
def smooth_labels(labels: list[int], k: int = 3) -> list[int]:
    """Majority filter: removes single-window speaker flickers."""
    if len(labels) < k or k < 2:
        return list(labels)
    half = k // 2
    out = []
    for i in range(len(labels)):
        win = labels[max(0, i - half): i + half + 1]
        vals, counts = np.unique(win, return_counts=True)
        best = vals[counts == counts.max()]
        out.append(labels[i] if labels[i] in best else int(best[0]))
    return out


def windows_to_turns(windows: list[tuple[float, float]], labels: list[int]) -> list[Turn]:
    """Consecutive windows with the same label become one turn.
    Overlapping windows are split at their midpoints."""
    if not windows:
        return []
    turns: list[Turn] = []
    for i, ((ws, we), lab) in enumerate(zip(windows, labels)):
        start = ws if i == 0 or windows[i - 1][1] < ws else (windows[i - 1][1] + ws) / 2
        end = we if i == len(windows) - 1 or windows[i + 1][0] > we else (we + windows[i + 1][0]) / 2
        name = str(lab)
        if turns and turns[-1].speaker == name and start - turns[-1].end <= 0.05:
            turns[-1].end = end
        else:
            turns.append(Turn(start, end, name))
    return turns


def merge_rare_clusters(labels: np.ndarray, embeddings: np.ndarray, min_share: float = 0.05) -> np.ndarray:
    """Clusters holding <min_share of windows are usually noise (cough, music):
    re-assign them to the nearest real cluster."""
    labels = labels.copy()
    uniq, counts = np.unique(labels, return_counts=True)
    keep = [u for u, c in zip(uniq, counts) if c / len(labels) >= min_share]
    if not keep or len(keep) == len(uniq):
        return labels
    centroids = {k: embeddings[labels == k].mean(axis=0) for k in keep}
    for u in uniq:
        if u in keep:
            continue
        idx = np.where(labels == u)[0]
        for i in idx:
            e = embeddings[i]
            labels[i] = max(keep, key=lambda k: float(np.dot(e, centroids[k]) /
                                                   (np.linalg.norm(e) * np.linalg.norm(centroids[k]) + 1e-9)))
    return labels


# --------------------------------------------------------------------------
# Turns -> speaker-attributed segments
# --------------------------------------------------------------------------
def speaker_at(t: float, turns: list[Turn]) -> str | None:
    if not turns:
        return None
    for tr in turns:
        if tr.start <= t <= tr.end:
            return tr.speaker
    # in a gap: nearest turn
    return min(turns, key=lambda tr: min(abs(t - tr.start), abs(t - tr.end))).speaker


def _overlap_speaker(seg: Segment, turns: list[Turn]) -> str | None:
    best, best_ov = None, 0.0
    totals: dict[str, float] = {}
    for tr in turns:
        ov = min(seg.end, tr.end) - max(seg.start, tr.start)
        if ov > 0:
            totals[tr.speaker] = totals.get(tr.speaker, 0.0) + ov
    for spk, ov in totals.items():
        if ov > best_ov:
            best, best_ov = spk, ov
    return best or speaker_at((seg.start + seg.end) / 2, turns)


def split_by_speaker(segments: list[Segment], turns: list[Turn]) -> list[Segment]:
    """Give every segment a speaker, splitting segments that span a speaker change."""
    if not turns:
        return segments
    out: list[Segment] = []
    for seg in segments:
        if not seg.words:
            out.append(Segment(len(out), seg.start, seg.end, seg.text, seg.original_text,
                               speaker=_overlap_speaker(seg, turns)))
            continue
        groups: list[tuple[str | None, list[Word]]] = []
        for w in seg.words:
            spk = speaker_at((w.start + w.end) / 2, turns)
            if groups and groups[-1][0] == spk:
                groups[-1][1].append(w)
            else:
                groups.append((spk, [w]))
        groups = _absorb_tiny_groups(groups)
        for spk, words in groups:
            text = "".join(w.text for w in words).strip()
            if not text:
                continue
            out.append(Segment(len(out), words[0].start, words[-1].end, text,
                               seg.original_text if len(groups) == 1 else None,
                               words=words, speaker=spk))
    return out


def _absorb_tiny_groups(groups, min_words: int = 2):
    """A 1-word 'speaker change' is almost always a boundary error: give it to a neighbour."""
    if len(groups) < 2:
        return groups
    changed = True
    while changed and len(groups) > 1:
        changed = False
        for i, (spk, words) in enumerate(groups):
            if len(words) < min_words:
                j = i - 1 if i > 0 else i + 1
                nspk, nwords = groups[j]
                merged = nwords + words if j < i else words + nwords
                groups[j] = (nspk, merged)
                del groups[i]
                changed = True
                break
    # neighbours may now share a speaker
    merged_groups = [groups[0]]
    for spk, words in groups[1:]:
        if merged_groups[-1][0] == spk:
            merged_groups[-1] = (spk, merged_groups[-1][1] + words)
        else:
            merged_groups.append((spk, words))
    return merged_groups


def name_speakers(segments: list[Segment]) -> dict[str, str]:
    """Raw cluster ids -> 'Speaker 1', 'Speaker 2' ... in order of first appearance."""
    names: dict[str, str] = {}
    for seg in segments:
        if seg.speaker is not None and seg.speaker not in names:
            names[seg.speaker] = f"Speaker {len(names) + 1}"
    for seg in segments:
        if seg.speaker is not None:
            seg.speaker = names[seg.speaker]
    return names


def attribute_speakers(segments: list[Segment], turns: list[Turn]) -> list[Segment]:
    """Full post-processing: split, tidy tiny fragments (same speaker only), rename."""
    segs = split_by_speaker(segments, turns)
    segs = merge_short(segs)
    name_speakers(segs)
    return segs
