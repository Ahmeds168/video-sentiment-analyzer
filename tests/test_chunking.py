"""Long files in parts: where the cuts go, and how the parts' results are put back together
(app/pipeline/chunking.py, app/chunked.py)."""
import json
import shutil
import subprocess

import numpy as np
import pytest

from app.pipeline.chunking import (Part, assign, match_speakers, merge_segments, merge_visual, merged_speakers,
                                   owner, parse_silences, plan_parts, speaker_clips, voice_signature)

FFMPEG_LOG = """
[silencedetect @ 0x1] silence_start: 297.51
[silencedetect @ 0x1] silence_end: 299.02 | silence_duration: 1.51
size=N/A time=00:10:00.00 bitrate=N/A speed= 900x
[silencedetect @ 0x1] silence_start: 601.2
[silencedetect @ 0x1] silence_end: 601.6 | silence_duration: 0.4
[silencedetect @ 0x1] silence_start: 1195.0
"""


def rec(i, start, end, text="words", speaker=None, window=None):
    r = {"id": i, "start": start, "end": end, "text": text, "categories": {}}
    if speaker:
        r["speaker"] = speaker
    if window is not None:
        r["window"] = window
    return r


# ----------------------------------------------------------------------------- where to cut
def test_silences_are_read_from_ffmpeg_output():
    # the last pause runs to the end of the file (no silence_end): not a place to cut
    assert parse_silences(FFMPEG_LOG) == [(297.51, 299.02), (601.2, 601.6)]


def test_short_file_is_one_part():
    parts = plan_parts(500, [], part_seconds=600)
    assert len(parts) == 1 and (parts[0].start, parts[0].end) == (0.0, 500)


def test_cuts_move_to_a_pause_near_the_planned_time():
    # 25 minutes -> 3 parts of about 500 s; pauses near 500 and 1000
    silences = [(470.0, 470.3), (512.0, 514.0), (990.0, 991.0), (1100.0, 1105.0)]
    parts = plan_parts(1500, silences, part_seconds=600, overlap=5)
    assert len(parts) == 3
    assert parts[0].core_end == pytest.approx(513.0)     # the longer, closer pause wins over 470
    assert parts[1].core_end == pytest.approx(990.5)     # 1100 is too far from 1000
    # each part reaches 5 s past its cuts; the stretches it answers for tile the file exactly
    assert (parts[1].start, parts[1].end) == (pytest.approx(508.0), pytest.approx(995.5))
    assert parts[0].start == 0 and parts[-1].end == 1500
    assert [p.core_start for p in parts[1:]] == [p.core_end for p in parts[:-1]]


def test_without_a_pause_the_cut_falls_at_the_planned_time():
    parts = plan_parts(1800, [], part_seconds=600, overlap=4)
    assert [p.core_end for p in parts] == [600.0, 1200.0, 1800.0]
    assert all(p.length <= 608 for p in parts)


def test_two_hours_become_twelve_parts_of_at_most_ten_minutes():
    parts = plan_parts(7200, [], part_seconds=600, overlap=5)
    assert len(parts) == 12
    assert max(p.core_end - p.core_start for p in parts) <= 600


def test_parts_are_shared_round_robin_with_the_coordinating_gpu_first():
    parts = plan_parts(7200, [], part_seconds=600)
    shares = assign(parts, 4)
    assert [[p.index for p in s] for s in shares] == [[0, 4, 8], [1, 5, 9], [2, 6, 10], [3, 7, 11]]
    assert len(assign(parts[:2], 4)) == 2          # never more workers than parts


def test_part_round_trips_through_a_dict():
    p = Part(2, 95.0, 205.0, 100.0, 200.0)
    assert Part.from_dict(json.loads(json.dumps(p.as_dict()))) == p


# ----------------------------------------------------------------------------- times and overlap
PARTS = [Part(0, 0.0, 105.0, 0.0, 100.0), Part(1, 95.0, 205.0, 100.0, 200.0), Part(2, 195.0, 260.0, 200.0, 260.0)]


def test_owner_of_a_moment_is_the_part_between_its_cuts():
    assert [owner(t, PARTS) for t in (0, 99.9, 100, 199, 200, 260)] == [0, 0, 1, 1, 2, 2]


def test_times_move_to_the_files_clock_and_the_overlap_is_kept_once():
    part0 = [rec(0, 10.0, 14.0), rec(1, 96.0, 99.0, "said once, heard twice")]
    # part 1 starts at 95 s: its 1..4 s is the file's 96..99 s, the same sentence again
    part1 = [rec(0, 1.0, 4.0, "said once, heard twice"), rec(1, 30.0, 33.5)]
    part2 = [rec(0, 20.0, 24.0)]
    out = merge_segments([part0, part1, part2], PARTS)
    assert [(r["start"], r["end"]) for r in out] == [(10.0, 14.0), (96.0, 99.0), (125.0, 128.5), (215.0, 219.0)]
    assert [r["id"] for r in out] == [0, 1, 2, 3]
    assert [r["_part"] for r in out] == [0, 0, 1, 2]
    assert sum(r["text"] == "said once, heard twice" for r in out) == 1


def test_a_sentence_cut_off_at_a_parts_edge_comes_from_the_part_that_heard_it_whole():
    # the cut is at 100 s and part 0 stops at 105 s. This sentence starts at 98 s (part 0's stretch) but
    # runs to 107 s, so part 0 heard it cut off; part 1, which starts at 95 s, heard all of it.
    part0 = [rec(0, 90.0, 97.5, "before"), rec(1, 98.0, 104.8, "the sentence, cut")]
    part1 = [rec(0, 3.0, 12.0, "the sentence, whole"), rec(1, 12.5, 20.0, "after")]
    out = merge_segments([part0, part1, []], PARTS)
    assert [r["text"] for r in out] == ["before", "the sentence, whole", "after"]
    assert (out[1]["start"], out[1]["end"]) == (98.0, 107.0)


def test_a_sentence_split_differently_by_two_parts_is_kept_once():
    # part 1 starts mid-sentence (cut off at its first second) and splits the rest just after the cut,
    # so its "across the cut" (100.1..102.4 s) is in its own stretch but repeats part 0's sentence
    part0 = [rec(0, 96.0, 102.5, "one sentence across the cut")]
    part1 = [rec(0, 0.2, 4.0, "sentence across"), rec(1, 5.1, 7.4, "across the cut"), rec(2, 9.0, 12.0, "next")]
    out = merge_segments([part0, part1, []], PARTS)
    assert [r["text"] for r in out] == ["one sentence across the cut", "next"]


def test_context_windows_are_renumbered_so_parts_never_share_one():
    part0 = [rec(0, 1, 3, window=0), rec(1, 4, 6, window=1)]
    part1 = [rec(0, 10, 12, window=0), rec(1, 13, 15, window=0)]
    out = merge_segments([part0, part1, [rec(0, 10, 12, window=0)]], PARTS)
    assert [r["window"] for r in out] == [0, 1, 2, 2, 3]


def test_frames_move_to_the_files_clock_and_overlapping_frames_are_kept_once():
    vis0 = {"interval": 2.0, "model": "clip", "frames": [{"t": 99.0, "scores": {"gore": 0.9}},
                                                         {"t": 101.0, "scores": {"gore": 0.9}}],
            "thumbs": {"99.0": "thumb-a", "101.0": "thumb-b"}, "safety": {"model": "sg", "frames_checked": 2}}
    vis1 = {"interval": 2.0, "model": "clip", "frames": [{"t": 4.0, "scores": {"gore": 0.8}},
                                                         {"t": 6.0, "scores": {"gore": 0.1}}],
            "thumbs": {"4.0": "thumb-c"}, "safety": {"model": "sg", "frames_checked": 1}}
    out = merge_visual([vis0, vis1, None], PARTS)
    assert [f["t"] for f in out["frames"]] == [99.0, 101.0]          # part 1's 4.0 s = 99 s: part 0's
    assert out["thumbs"] == {"99.0": "thumb-a"} and out["safety"]["frames_checked"] == 3
    assert merge_visual([None, None, None], PARTS) is None


# ----------------------------------------------------------------------------- speakers
def unit(*v):
    v = np.asarray(v, dtype=float)
    return (v / np.linalg.norm(v)).tolist()


ALI, SARA, HOST = unit(1, 0, 0), unit(0, 1, 0), unit(0, 0, 1)


def sig(**voices):
    return {name: {"embedding": emb, "seconds": 60.0} for name, emb in voices.items()}


def test_voices_are_matched_across_parts_even_when_their_numbers_swap():
    noisy = lambda v, d: unit(*(np.asarray(v) + np.asarray(d)))  # noqa: E731
    sigs = [sig(**{"Speaker 1": ALI, "Speaker 2": SARA}),
            sig(**{"Speaker 1": noisy(SARA, [0.1, 0, 0.05]), "Speaker 2": noisy(ALI, [0, 0.1, 0])}),
            sig(**{"Speaker 1": HOST, "Speaker 2": noisy(ALI, [0, 0.05, 0.05])})]
    m = match_speakers(sigs, threshold=0.55)
    assert m[(0, "Speaker 1")] == m[(1, "Speaker 2")] == m[(2, "Speaker 2")]
    assert m[(0, "Speaker 2")] == m[(1, "Speaker 1")]
    assert len({m[(0, "Speaker 1")], m[(0, "Speaker 2")], m[(2, "Speaker 1")]}) == 3


def test_two_speakers_of_one_part_are_never_joined_by_voice_alone():
    close = unit(1, 0.2, 0)
    m = match_speakers([sig(**{"Speaker 1": ALI, "Speaker 2": close})], threshold=0.55)
    assert m[(0, "Speaker 1")] != m[(0, "Speaker 2")]


def test_the_uploaders_speaker_count_is_reached_by_joining_the_closest_voices():
    sigs = [sig(**{"Speaker 1": ALI, "Speaker 2": SARA}), sig(**{"Speaker 1": HOST})]
    assert len(set(match_speakers(sigs, threshold=0.55).values())) == 3
    m = match_speakers(sigs, threshold=0.55, num_speakers=2)
    assert len(set(m.values())) == 2 and m[(0, "Speaker 1")] != m[(0, "Speaker 2")]
    # one part split one person in two, and the uploader said 1: the same-part rule gives way
    one = match_speakers([sig(**{"Speaker 1": ALI, "Speaker 2": unit(1, 0.1, 0)})], num_speakers=1)
    assert len(set(one.values())) == 1


def test_whole_file_speaker_names_follow_first_appearance():
    records = [{**rec(0, 0, 2, speaker="Speaker 1"), "_part": 0}, {**rec(1, 3, 5, speaker="Speaker 2"), "_part": 0},
               {**rec(2, 101, 103, speaker="Speaker 1"), "_part": 1},
               {**rec(3, 104, 106, speaker="Speaker 2"), "_part": 1},
               {**rec(4, 107, 109), "_part": 1}]
    mapping = {(0, "Speaker 1"): 5, (0, "Speaker 2"): 2, (1, "Speaker 1"): 2}     # (1, Speaker 2) unmatched
    out = merged_speakers(records, mapping)
    assert [r.get("speaker") for r in out] == ["Speaker 1", "Speaker 2", "Speaker 2", "Speaker 3", None]
    assert all("_part" not in r for r in out)


def test_voice_clips_are_spread_over_each_speakers_passages():
    segs = [{"start": 0, "end": 10, "speaker": "Speaker 1"}, {"start": 10, "end": 10.5, "speaker": "Speaker 2"},
            {"start": 11, "end": 13, "speaker": "Speaker 2"}, {"start": 20, "end": 400, "speaker": "Speaker 1"}]
    clips = speaker_clips(segs, clip=3.0, max_clips=40)
    assert clips["Speaker 2"] == [(11.0, 13.0)]              # 0.5 s is too short to describe a voice
    assert len(clips["Speaker 1"]) == 40 and clips["Speaker 1"][0] == (0.0, 3.0)
    assert clips["Speaker 1"][-1][1] <= 400
    assert voice_signature([[2, 0], [0, 2]]) == pytest.approx([0.70711, 0.70711], abs=1e-4)


# ----------------------------------------------------------------------------- cutting the file
@pytest.fixture
def long_media(tmp_path):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    path = tmp_path / "long.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=10",
                    "-f", "lavfi", "-i", "sine=frequency=220", "-t", "30", "-pix_fmt", "yuv420p",
                    "-shortest", str(path)], check=True)
    return path


def _duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                          str(path)], capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def test_a_part_is_cut_to_the_exact_stretch(long_media, tmp_path):
    from app.chunked import cut_part
    part = Part(1, 9.0, 21.0, 10.0, 20.0)
    out = cut_part(long_media, part, tmp_path, has_video=True)
    assert out.suffix == ".mkv" and _duration(out) == pytest.approx(12.0, abs=0.15)
    audio = cut_part(long_media, part, tmp_path, has_video=False)
    assert audio.suffix == ".wav" and _duration(audio) == pytest.approx(12.0, abs=0.05)
