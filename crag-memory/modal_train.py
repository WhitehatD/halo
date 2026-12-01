"""Train Ministral 3 3B on memory-QA rows with Halo on Modal (one GPU).

  python -m modal volume put halo-runs <local sft-train.jsonl> /data/crag-memory/sft-train.jsonl
  python -m modal run crag-memory/modal_train.py::smoke     # 10 steps: the pipeline end to end
  python -m modal run crag-memory/modal_train.py::train     # the full SFT run in the config
"""

import os
import pathlib
import subprocess

import modal

HERE = pathlib.Path(__file__).parent
CONFIG = os.environ.get("CRAG_SFT_CONFIG", "ministral3-3b-memory-sft-v2.yaml")
GPU = "H200"  # 141 GB: a full fine-tune of the 3B composite with 8k rows fits with room to spare

app = modal.App("crag-memory-ministral3")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({
        "PYTHONPATH": "/workspace",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/mnt/halo/hf",
        "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        "TMPDIR": "/mnt/halo/tmp",
        "HALO_DATA_ROOT": "/mnt/halo",
    })
    .add_local_dir(HERE / "configs", "/cfg")
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _sft(*overrides: str) -> int:
    for sub in ("hf/datasets", "tmp", "checkpoints", "logs"):
        pathlib.Path("/mnt/halo", sub).mkdir(parents=True, exist_ok=True)
    cmd = ["python", "scripts/training/sft.py", f"/cfg/{CONFIG}", *overrides]
    print(" ".join(cmd), flush=True)
    rc = subprocess.run(cmd, cwd="/workspace").returncode
    volume.commit()
    return rc


@app.function(image=image, gpu=GPU, volumes={"/mnt/halo": volume}, timeout=3600)
def smoke_remote() -> int:
    return _sft("--max_steps=10", "--eval_strategy=no", "--save_strategy=no",
                "--output_dir=/mnt/halo/checkpoints/ministral3-3b-memory-smoke")


@app.function(image=image, gpu=GPU, volumes={"/mnt/halo": volume}, timeout=8 * 3600)
def train_remote() -> int:
    return _sft()


@app.local_entrypoint()
def smoke() -> None:
    if smoke_remote.remote() != 0:
        raise SystemExit("smoke run failed")


@app.local_entrypoint()
def train() -> None:
    if train_remote.remote() != 0:
        raise SystemExit("training run failed")
