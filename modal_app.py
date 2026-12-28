"""Run project commands on Modal. Each argument is one command; several run in parallel.

.venv/bin/modal run modal_app.py "python -m pytest -q tests"
.venv/bin/modal run --detach modal_app.py "python train.py --config configs/tiny_synthetic.yaml"

Everything written to runs/ is kept in the "vjepa2-runs" volume:
.venv/bin/modal volume get vjepa2-runs tiny/latest.pt
"""

import os
import subprocess

import modal

# Applies to this app only; some workspaces still default to a version the client has dropped.
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

ROOT = "/root/vjepa2"
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "numpy", "pyyaml", "av", "pytest")
    .workdir(ROOT)
    .add_local_dir(".", ROOT, ignore=[".venv", "runs", "**/__pycache__", ".pytest_cache", ".git"])
)
app = modal.App("vjepa2", image=image)
runs = modal.Volume.from_name("vjepa2-runs", create_if_missing=True)


@app.function(gpu="A10", cpu=8, memory=16384, timeout=60 * 60, volumes={f"{ROOT}/runs": runs})
def run(command):
    print(f"$ {command}", flush=True)
    code = subprocess.run(command, shell=True, cwd=ROOT, executable="/bin/bash").returncode
    runs.commit()
    return code


@app.local_entrypoint()
def main(*commands):
    if not commands:
        raise SystemExit(__doc__)
    codes = list(run.map(commands))
    for command, code in zip(commands, codes):
        print(f"exit {code}: {command}")
    if any(codes):
        raise SystemExit(1)
