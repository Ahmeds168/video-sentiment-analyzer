"""Spectra on Modal: the dashboard and the analysis, without Colab.

  web          the dashboard (CPU, sleeps when unused)       https://<workspace>--spectra-web.modal.run
  Worker       the analysis (L4 GPU, starts only for a job, one job at a time)
  PartWorker   helper GPUs for a long file: it is cut at pauses into parts of about 10 minutes, and
               up to SPECTRA_PARALLEL_PARTS GPUs (Worker plus helpers, 4 by default) analyse parts at
               once, then Worker merges them into one report (app/chunked.py)
  check_inbox  every 5 minutes: starts an analysis for each new customer upload, so a report
               is waiting in the dashboard by the time you look. You still review it and send the link.

Deploy (the GitHub workflow .github/workflows/deploy-modal.yml does this on every push):
    pip install modal && modal deploy deploy/modal_app.py

One-time setup is in README.md ("Run on Modal"). Settings come from a Modal secret named
"spectra" holding the same values as the Colab secrets (VSA_R2_*, HF_TOKEN, ...). The dashboard
runs without a password here (the workflow does not copy VSA_PASSWORD).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
CODE = "/root/spectra"
DATA = "/data"
MODELS = "/models"                                   # inside the image, filled at build time
GPU = os.environ.get("SPECTRA_GPU", "L4")          # T4 is cheaper but slower; L4 fits every model at once
# GPUs one long file may use at once (the job's own Worker plus helpers). Modal bills GPU seconds, so more
# GPUs make a long file finish sooner at about the same cost; this cap keeps one huge file from running up
# the bill all at once. 1 = never split.
PARALLEL_PARTS = max(1, int(os.environ.get("SPECTRA_PARALLEL_PARTS", "4")))
PY_SITE = "/usr/local/lib/python3.11/site-packages"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libglib2.0-0", "libsndfile1")
    # PyTorch's CUDA 12.6 build: it brings cuBLAS 12 and cuDNN 9, which faster-whisper (CTranslate2)
    # needs. The default PyPI build moved to a newer CUDA, so Whisper couldn't find libcublas.so.12
    # and fell back to the CPU.
    .pip_install("torch>=2.4", "torchaudio>=2.4", index_url="https://download.pytorch.org/whl/cu126")
    .pip_install("nvidia-cublas-cu12", "nvidia-cudnn-cu12>=9,<10")
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
    .env({
        "VSA_DATA_DIR": DATA,
        # Models live inside the image (downloaded by the build step below), not in the volume, so a
        # new GPU container starts with them on disk instead of fetching them before the first video.
        "HF_HOME": f"{MODELS}/huggingface",
        "TORCH_HOME": f"{MODELS}/torch",
        "VSA_MODELS_DIR": MODELS,
        # ShieldGemma (8.6 GB, gated, used only when frames are flagged) still downloads once into the volume
        "VSA_SAFETY_CACHE": f"{DATA}/models/safety",
        "PYTHONUNBUFFERED": "1",
        # faster-whisper (CTranslate2) looks for cuBLAS/cuDNN on the library path; PyTorch's
        # wheels bring them, they just aren't on the path (the same fix as the Colab notebook).
        "LD_LIBRARY_PATH": f"{PY_SITE}/nvidia/cublas/lib:{PY_SITE}/nvidia/cudnn/lib",
    })
    # Download every model into the image while it builds (about 14 GB; adds several minutes to a build
    # that changes requirements.txt or this list, and nothing to a build that only changes the app code).
    .add_local_file(ROOT / "deploy" / "prefetch_models.py", "/root/prefetch_models.py", copy=True)
    .run_commands("python /root/prefetch_models.py")
    .add_local_dir(ROOT, CODE, ignore=[".git", ".github", "data", "portal", "cloudflare", "tests", "**/__pycache__",
                                       "**/node_modules", "*.ipynb", "deploy/*.sh"])
)

app = modal.App("spectra", image=image)
volume = modal.Volume.from_name("spectra-data", create_if_missing=True)
states = modal.Dict.from_name("spectra-jobs", create_if_missing=True)
secret = modal.Secret.from_name("spectra")


def _setup():
    if CODE not in sys.path:
        sys.path.insert(0, CODE)
    os.chdir(CODE)
    from app.config import get_settings
    s = get_settings()
    s.upload_dir.mkdir(parents=True, exist_ok=True)
    s.results_dir.mkdir(parents=True, exist_ok=True)
    return s


def _intake(settings):
    from app.intake import IntakeStore
    from app.share import ShareStore
    store = IntakeStore(settings, ShareStore(settings))
    return store if store.enabled else None


@app.cls(gpu=GPU, volumes={DATA: volume}, secrets=[secret], timeout=3 * 3600, max_containers=1,
         scaledown_window=120, cpu=4, memory=32768)
class Worker:
    @modal.enter()
    def load(self):
        import ctypes
        for lib in ("libcublas.so.12", "libcudnn.so.9"):
            try:
                ctypes.CDLL(lib)
            except OSError as exc:
                print(f"WARNING: {lib} not loadable ({exc}); Whisper would fall back to the slow CPU path", flush=True)
        self.settings = _setup()
        from app.config import load_taxonomy
        from app.pipeline.analyzer import VideoAnalyzer
        self.analyzer = VideoAnalyzer(self.settings, load_taxonomy(self.settings.categories_path))
        self.intake = _intake(self.settings)

    @modal.method()
    def run(self, spec: dict):
        from app.remote_worker import run_job
        volume.reload()                    # see a file the dashboard has just saved
        parts = None
        if PARALLEL_PARTS > 1:
            helper = PartWorker()
            parts = {"workers": PARALLEL_PARTS, "spawn": lambda task: helper.run_parts.spawn(task)}
        run_job(spec, analyzer=self.analyzer, settings=self.settings, states=states, intake=self.intake,
                commit=volume.commit, ntfy_topic=os.environ.get("VSA_NTFY_TOPIC"), parts=parts)

    @modal.method()
    def analyze_text(self, text: str, mode: str = "thorough") -> dict:
        return self.analyzer.analyze_text(text, mode=mode)


@app.cls(gpu=GPU, volumes={DATA: volume}, secrets=[secret], timeout=3 * 3600,
         max_containers=max(1, PARALLEL_PARTS - 1), scaledown_window=60, cpu=4, memory=32768)
class PartWorker:
    """A helper GPU for a long file: analyses the parts Worker hands it and returns their reports.
    It never runs the second check (Worker does that once, on the merged report)."""

    @modal.enter()
    def load(self):
        self.settings = _setup()
        from app.config import load_taxonomy
        from app.pipeline.analyzer import VideoAnalyzer
        self.analyzer = VideoAnalyzer(self.settings, load_taxonomy(self.settings.categories_path))

    @modal.method()
    def run_parts(self, task: dict) -> list[dict]:
        from app.remote_worker import run_part_task
        volume.reload()                    # see the file Worker has just saved (a link or customer upload)
        return run_part_task(task, analyzer=self.analyzer, states=states)


def _manager(settings):
    from app.remote import RemoteJobManager
    worker = Worker()
    return RemoteJobManager(settings, states=states, spawn=lambda spec: worker.run.spawn(spec),
                            call_text=lambda text, mode: worker.analyze_text.remote(text, mode),
                            reload=volume.reload, commit=volume.commit,
                            cancel=lambda call_id, force: modal.FunctionCall.from_id(call_id).cancel(
                                terminate_containers=force))


@app.function(volumes={DATA: volume}, secrets=[secret], cpu=1, memory=2048, timeout=600,
              scaledown_window=300, max_containers=1)
@modal.concurrent(max_inputs=50)
@modal.asgi_app(label="spectra-web")
def web():
    settings = _setup()
    from app.main import create_app
    return create_app(job_manager=lambda s: _manager(settings))


@app.function(volumes={DATA: volume}, secrets=[secret], cpu=0.25, memory=512, timeout=300,
              schedule=modal.Period(minutes=5))
def check_inbox():
    """Start the analysis of every new customer upload (a few CPU seconds; costs almost nothing)."""
    if os.environ.get("VSA_AUTO_ANALYZE", "1") == "0":
        return
    settings = _setup()
    intake = _intake(settings)
    if intake is None:
        print("Customer uploads aren't set up (R2 settings missing)")
        return
    from app.remote import intake_spec
    from app.remote_worker import pending_uploads
    jobs = _manager(settings)
    for rec in pending_uploads(intake):
        intake.mark(rec["id"], auto_attempts=int(rec.get("auto_attempts") or 0) + 1)
        spec = intake_spec(rec)
        job = jobs._start(spec)
        intake.mark(rec["id"], status="analysing", job_id=job.id)
        print(f"started job {job.id} for upload {rec['id']}")
