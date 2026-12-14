"""A long file analysed in parts end to end (app/chunked.py, app/remote_worker.py): the models are the
fakes from tests/fakes.py, ffmpeg is real, and Modal's helper GPUs are plain function calls."""
import json
import shutil
import subprocess

import pytest

from app.config import Settings, load_taxonomy
from app.pipeline.analyzer import VideoAnalyzer
from app.remote_worker import run_job, run_part_task
from tests.fakes import FakeAudio, FakeDiarizer, FakeText, FakeTranscriber, FakeVisual

pytest.importorskip("soundfile")


@pytest.fixture
def media(tmp_path):
    """24 s of video. Its sound changes volume every 4 s (quiet, loud, quiet ...), which the fake
    diarizer hears as speaker A, B, A ... and the fake voice embedding tells apart."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")

    def make(seconds):
        path = tmp_path / f"talk{seconds}.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=10",
                        "-f", "lavfi", "-i", f"aevalsrc=(0.1+0.2*mod(floor(t/4)\\,2))*sin(2*PI*220*t):s=16000:d={seconds}",
                        "-t", str(seconds), "-pix_fmt", "yuv420p", "-shortest", str(path)], check=True)
        return path
    return make


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("VSA_DATA_DIR", str(tmp_path / "data"))
    s = Settings(device="cpu", split_longer_than=10, part_seconds=8, part_overlap=0)
    s.upload_dir.mkdir(parents=True, exist_ok=True)
    s.results_dir.mkdir(parents=True, exist_ok=True)
    return s


def analyzer(settings):
    return VideoAnalyzer(settings, load_taxonomy(), text=FakeText(), audio=FakeAudio(), visual=FakeVisual(),
                         transcriber=FakeTranscriber(), diarizer=FakeDiarizer())


class Helper:
    """Stands in for a Modal FunctionCall: busy on the first look, then runs the helper GPU's work."""

    def __init__(self, task, settings, states):
        self.task, self.settings, self.states = task, settings, states
        self.looks, self.cancelled = 0, False

    def get(self, timeout=None):
        self.looks += 1
        if self.looks == 1:
            raise TimeoutError()
        return run_part_task(self.task, analyzer=analyzer(self.settings), states=self.states)

    def cancel(self):
        self.cancelled = True


def start(settings, path, states, spawned, workers=3):
    job_id = "abcdef123456"
    states[job_id] = {"id": job_id, "status": "queued"}
    spec = {"kind": "analyze", "job_id": job_id, "path": str(path), "filename": "talk.mp4", "mode": "fast"}

    def spawn(task):
        h = Helper(json.loads(json.dumps(task)), settings, states)      # tasks travel as JSON-like data
        spawned.append(h)
        return h
    result = run_job(spec, analyzer=analyzer(settings), settings=settings, states=states,
                     parts={"workers": workers, "spawn": spawn})
    return job_id, result


def test_long_file_is_analysed_in_parts_and_merged_into_one_report(settings, media):
    states, spawned = {}, []
    job_id, report = start(settings, media(24), states, spawned)
    assert report is not None, states[job_id].get("error")
    assert len(spawned) == 2 and all(h.looks == 2 for h in spawned)       # 3 parts: one here, two on helpers
    meta, segs = report["meta"], report["segments"]
    assert meta["parts"]["count"] == 3 and meta["parts"]["gpus"] == 3 and meta["parts"]["cuts"] == [8.0, 16.0]
    assert meta["duration"] == pytest.approx(24, abs=0.2) and "speaker_signatures" not in meta
    # every part's passages on the file's clock, in order, numbered for the whole file
    assert [s["start"] for s in segs] == [0.0, 4.0, 8.0, 12.0, 16.0, 20.0]
    assert [s["id"] for s in segs] == list(range(6))
    # the same two voices in every part: matched up, not six speakers
    assert [s["speaker"] for s in segs] == ["Speaker 1", "Speaker 2"] * 3
    assert [sp["id"] for sp in report["overall"]["speakers"]] == ["Speaker 1", "Speaker 2"]
    # scores come from all the merged passages
    assert report["overall"]["risk_score"] >= 70
    assert "islamophobia" in {f["id"] for f in report["overall"]["flags"]}
    assert [f["t"] for f in report["visual"]["frames"]] == [1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0,
                                                            17.0, 19.0, 21.0, 23.0]
    # the job is done, the report is saved, and the helpers' progress notes are gone
    assert states[job_id]["status"] == "done"
    assert json.loads((settings.results_dir / f"{job_id}.json").read_text())["meta"]["parts"]["count"] == 3
    assert list(states) == [job_id]


def test_short_file_keeps_the_single_pass(settings, media):
    states, spawned = {}, []
    job_id, report = start(settings, media(8), states, spawned)
    assert report is not None and spawned == [] and "parts" not in report["meta"]


def test_without_helper_gpus_a_long_file_is_one_pass(settings, media):
    states, spawned = {}, []
    _, report = start(settings, media(24), states, spawned, workers=1)
    assert report is not None and spawned == [] and "parts" not in report["meta"]


def test_stop_while_waiting_for_helpers_cancels_them(settings, media, monkeypatch):
    states, spawned = {}, []

    class Stuck(Helper):
        def get(self, timeout=None):
            states["abcdef123456"] = {**states["abcdef123456"], "stop_requested": 1}
            raise TimeoutError()

    job_id = "abcdef123456"
    states[job_id] = {"id": job_id, "status": "queued"}
    spec = {"kind": "analyze", "job_id": job_id, "path": str(media(24)), "filename": "talk.mp4", "mode": "fast"}

    def spawn(task):
        spawned.append(Stuck(task, settings, states))
        return spawned[-1]
    import time
    clock = {"t": time.time()}

    def fast_time():                     # the Stop check reads the job state every 3 s; skip the wait
        clock["t"] += 5
        return clock["t"]
    monkeypatch.setattr(time, "time", fast_time)
    assert run_job(spec, analyzer=analyzer(settings), settings=settings, states=states,
                   parts={"workers": 3, "spawn": spawn}) is None
    assert states[job_id]["status"] == "stopped"
    assert spawned and all(h.cancelled for h in spawned)
