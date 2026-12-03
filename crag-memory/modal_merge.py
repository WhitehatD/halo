"""Interpolate a fine-tuned checkpoint with its base model (WiSE-FT) on Modal, CPU only.

merged = base + alpha * (tuned - base), written beside the checkpoint as a servable model directory. The base is
the Hub model unless --base names another checkpoint, which makes it a soup of two fine-tunes.

  python -m modal run crag-memory/modal_merge.py --tuned /mnt/halo/checkpoints/<run>/checkpoint-N --alphas 0.3,0.5,0.7
  python -m modal run crag-memory/modal_merge.py --tuned <ckpt-B> --base <ckpt-A> --alphas 0.5 --label soup
"""

import json
import pathlib
import shutil

import modal

app = modal.App("crag-memory-merge")
image = (
    modal.Image.from_registry("vllm/vllm-openai:v0.32.0",
                              setup_dockerfile_commands=["RUN ln -sf \"$(command -v python3)\" /usr/local/bin/python"])
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf"})
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
BASE = "mistralai/Ministral-3-3B-Instruct-2512-BF16"


def _tensors(paths) -> dict:
    from safetensors.torch import load_file  # noqa: PLC0415 - only present in the remote image
    out = {}
    for p in paths:
        out.update(load_file(str(p)))
    return out


@app.function(image=image, cpu=8, memory=65536, volumes={"/mnt/halo": volume}, timeout=3600)
def merge(tuned: str, alphas: str, base_path: str = "", label: str = "wise") -> dict:
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from safetensors.torch import save_file  # noqa: PLC0415

    base_dir = pathlib.Path(base_path) if base_path else pathlib.Path(
        snapshot_download(BASE, allow_patterns=["model*.safetensors", "*.json"]))
    base = _tensors(sorted(base_dir.glob("model*.safetensors")))
    tuned_dir = pathlib.Path(tuned)
    ft = _tensors(sorted(tuned_dir.glob("model*.safetensors")))

    def norm(k: str) -> str:
        return k.replace("model.language_model.", "language_model.model.").replace(
            "model.vision_tower.", "vision_tower.").replace("model.multi_modal_projector.", "multi_modal_projector.")

    base_by = {norm(k): v for k, v in base.items()}
    missing = [k for k in ft if norm(k) not in base_by]
    shape = [k for k in ft if norm(k) in base_by and base_by[norm(k)].shape != ft[k].shape]
    report = {"tuned_keys": len(ft), "base_keys": len(base), "unmatched": len(missing), "shape_mismatch": len(shape),
              "unmatched_sample": missing[:5]}
    if missing or shape:
        return report  # fail loud: a partial merge would silently keep tuned weights for unmatched keys
    changed = sum(1 for k in ft if not (ft[k] == base_by[norm(k)]).all())
    report["changed_tensors"] = changed
    for a in (float(x) for x in alphas.split(",")):
        out = tuned_dir.parent / f"{tuned_dir.name}-{label}{int(round(a * 100))}"
        out.mkdir(parents=True, exist_ok=True)
        for f in tuned_dir.iterdir():
            if f.suffix in (".json", ".jinja") and f.name not in ("trainer_state.json",):
                shutil.copy(f, out / f.name)
        merged = {k: (base_by[norm(k)].float() + a * (v.float() - base_by[norm(k)].float())).to(v.dtype)
                  for k, v in ft.items()}
        save_file(merged, str(out / "model.safetensors"), metadata={"format": "pt"})
        report[str(a)] = str(out)
    volume.commit()
    return report


@app.local_entrypoint()
def main(tuned: str, alphas: str = "0.3,0.5,0.7", base: str = "", label: str = "wise") -> None:
    print(json.dumps(merge.remote(tuned, alphas, base, label), indent=2))
