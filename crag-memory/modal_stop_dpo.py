"""Train stop/continue DPO on one H200, then merge the adapter into v17 (Halo's merge script) on the same volume.

    python -m modal volume put halo-runs <pairs dir> /data/crag-memory/stop-pairs-<tag>
    python -m modal run --detach crag-memory/modal_stop_dpo.py --pairs stop-pairs-<tag> --run <name>
"""

import pathlib
import subprocess

import modal

HERE = pathlib.Path(__file__).parent
VOLUME = "/mnt/halo"
CONFIG = "ministral3-3b-stop-dpo.yaml"
GPUS = 4

app = modal.App("cortex-stop-dpo")
volume = modal.Volume.from_name("halo-runs", version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace:/w", "CUDA_DEVICE_MAX_CONNECTIONS": "1",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": f"{VOLUME}/hf",
          "HF_DATASETS_CACHE": f"{VOLUME}/hf/datasets", "TMPDIR": f"{VOLUME}/tmp", "HALO_DATA_ROOT": VOLUME,
          "HF_HUB_OFFLINE": "1"})
    .add_local_file(HERE / "train_stop_dpo.py", "/w/train_stop_dpo.py")
    .add_local_file(HERE / "datetool.py", "/w/datetool.py")
    .add_local_file(HERE / "configs" / CONFIG, f"/w/{CONFIG}")
)


@app.function(image=image, gpu=f"H200:{GPUS}", volumes={VOLUME: volume}, timeout=8 * 3600)
def train(pairs: str, run: str, overrides: list[str]) -> str:
    volume.reload()
    out = pathlib.Path(f"{VOLUME}/checkpoints/stop-dpo/{run}")
    out.parent.mkdir(parents=True, exist_ok=True)
    log = pathlib.Path(f"{VOLUME}/logs/stop-dpo-{run}.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    try:
        with log.open("w") as f:
            subprocess.run(["torchrun", f"--nproc_per_node={GPUS}", "/w/train_stop_dpo.py", f"/w/{CONFIG}", "--pairs",
                            f"{VOLUME}/data/crag-memory/{pairs}", "--output-dir", str(out), *overrides],
                           cwd="/workspace", check=True, stdout=f, stderr=subprocess.STDOUT)
            subprocess.run(["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir",
                            str(out / "adapter"), "--output_dir", str(out / "merged"), "--streaming"],
                           cwd="/workspace", check=True, stdout=f, stderr=subprocess.STDOUT)
    finally:
        volume.commit()
    return (out / "completed.json").read_text()


@app.function(image=image, cpu=8, memory=65536, volumes={VOLUME: volume}, timeout=3600)
def merge_scaled(run: str, scale: float) -> str:
    """Merge the trained adapter at a fraction of its strength (lora_alpha * scale), like v17's WiSE merge."""
    import json  # noqa: PLC0415
    import shutil  # noqa: PLC0415

    volume.reload()
    root = pathlib.Path(f"{VOLUME}/checkpoints/stop-dpo/{run}")
    tag = f"s{int(scale * 100)}"
    adapter = root / f"adapter-{tag}"
    shutil.copytree(root / "adapter", adapter, dirs_exist_ok=True)
    config = json.loads((adapter / "adapter_config.json").read_text())
    config["lora_alpha"] = config["lora_alpha"] * scale
    (adapter / "adapter_config.json").write_text(json.dumps(config, indent=2))
    subprocess.run(["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", str(adapter),
                    "--output_dir", str(root / f"merged-{tag}"), "--streaming"], cwd="/workspace", check=True)
    volume.commit()
    return str(root / f"merged-{tag}")


@app.local_entrypoint()
def main(pairs: str, run: str, overrides: str = ""):
    print(train.remote(pairs, run, overrides.split()))
