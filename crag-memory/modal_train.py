"""Train Ministral 3 3B on memory-QA rows with Halo on Modal (one GPU).

  python -m modal volume put halo-runs <local sft-train.jsonl> /data/crag-memory/sft-train.jsonl
  python -m modal run crag-memory/modal_train.py::smoke --config <name>.yaml   # 10 steps end to end
  python -m modal run crag-memory/modal_train.py::train --config <name>.yaml   # the full run
  python -m modal run crag-memory/modal_train.py::train --config <grpo>.yaml --method grpo-offline
  python -m modal run crag-memory/modal_train.py::train --config <smpo>.yaml --method smpo
"""

import pathlib
import subprocess

import modal

HERE = pathlib.Path(__file__).parent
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


SCRIPTS = {"sft": "scripts/training/sft.py", "grpo-offline": "scripts/training/grpo/offline.py",
           "smpo": "scripts/training/preference/smpo.py"}


def _run(method: str, config: str, *overrides: str) -> int:
    for sub in ("hf/datasets", "tmp", "checkpoints", "logs"):
        pathlib.Path("/mnt/halo", sub).mkdir(parents=True, exist_ok=True)
    cmd = ["python", SCRIPTS[method], f"/cfg/{config}", *overrides]
    print(" ".join(cmd), flush=True)
    rc = subprocess.run(cmd, cwd="/workspace").returncode
    volume.commit()
    return rc


@app.function(image=image, gpu=GPU, volumes={"/mnt/halo": volume}, timeout=3600)
def smoke_remote(config: str, method: str) -> int:
    return _run(method, config, "--max_steps=10", "--eval_strategy=no", "--save_strategy=no",
                "--output_dir=/mnt/halo/checkpoints/ministral3-3b-memory-smoke")


@app.function(image=image, gpu=GPU, volumes={"/mnt/halo": volume}, timeout=8 * 3600)
def train_remote(config: str, method: str) -> int:
    return _run(method, config)


@app.local_entrypoint()
def smoke(config: str, method: str = "sft") -> None:
    if smoke_remote.remote(config, method) != 0:
        raise SystemExit("smoke run failed")


@app.local_entrypoint()
def train(config: str, method: str = "sft") -> None:
    if train_remote.remote(config, method) != 0:
        raise SystemExit("training run failed")
