"""Spectra app package."""
import os

# TorchScript's GPU fuser compiles some scripted helpers at runtime (e.g. DeBERTa's
# relative-position code) and fails on newer CUDA/NVRTC with
# 'more than one instance of overloaded function "fabs"'. Running those helpers as
# plain PyTorch gives identical results. Must be set before torch is imported.
os.environ.setdefault("PYTORCH_JIT", "0")
