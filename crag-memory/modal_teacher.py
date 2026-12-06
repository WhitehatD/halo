"""Teacher traces on Modal: hf_teacher.py (open-weights teacher served by vLLM, then datagen/teacher.py) on one GPU,
reading prompts and gold from the halo-runs volume and writing the kept traces back to it.

  python -m modal run crag-memory/modal_teacher.py --prompts /data/q4/prompts-1.jsonl --gold /data/q4/gold.jsonl \
      --out /data/q4/traces-1.jsonl
"""

import pathlib
import subprocess

import modal

HERE = pathlib.Path(__file__).parent
app = modal.App("crag-memory-teacher")
image = (
    modal.Image.from_registry("vllm/vllm-openai:qwen4", setup_dockerfile_commands=[
        "RUN ln -sf \"$(command -v python3)\" /usr/local/bin/python"])
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf"})
    .add_local_file(HERE / "hf_teacher.py", "/crag/hf_teacher.py")
    .add_local_file(HERE / "datagen" / "teacher.py", "/crag/datagen/teacher.py")
    .add_local_file(HERE / "datagen" / "dialogs.py", "/crag/datagen/dialogs.py")
    .add_local_file(HERE / "datagen" / "pools.py", "/crag/datagen/pools.py")
    .add_local_file(HERE / "openai_chat.py", "/crag/openai_chat.py")
    .add_local_file(HERE / "datetool.py", "/crag/datetool.py")
    .add_local_file(HERE / "eval" / "grade.py", "/crag/eval/grade.py")
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, gpu="H200", volumes={"/mnt/halo": volume}, timeout=5 * 3600, max_containers=4)
def teach(model: str, prompts: str, gold: str, out: str, serve_args: str, workers: int) -> int:
    rc = subprocess.run(["python3", "/crag/hf_teacher.py", "--model", model, "--prompts", f"/mnt/halo{prompts}",
                         "--gold", f"/mnt/halo{gold}", "--out", f"/mnt/halo{out}", "--serve_args", serve_args,
                         "--workers", str(workers)], check=False).returncode
    volume.commit()
    return rc


@app.function(image=image, gpu="H200", volumes={"/mnt/halo": volume}, timeout=5 * 3600, max_containers=4)
def dialogs(model: str, serve_args: str, workers: int, job_args: str) -> int:
    rc = subprocess.run(["python3", "/crag/hf_teacher.py", "--model", model, "--job", "dialogs", "--serve_args",
                         serve_args, "--workers", str(workers), "--job_args", job_args], check=False).returncode
    volume.commit()
    return rc


@app.local_entrypoint()
def dialog_shards(split: str = "train", worlds: int = 300, shards: int = 3, start: int = 0,
                  model: str = "Qwen/Qwen4-35B-A3B-FP8", serve_args: str = "--reasoning-parser qwen4",
                  workers: int = 48) -> None:
    """datagen/dialogs.py over `worlds` seeds split into `shards` containers, writing /mnt/halo/data/dialogs/."""
    per = -(-worlds // shards)
    jobs = [(model, serve_args, workers,
             f"--split {split} --start {start + i * per} --worlds {min(per, worlds - i * per)} "
             f"--out /mnt/halo/data/dialogs/{split}-{i}.jsonl --cache_dir /mnt/halo/data/dialogs/cache")
            for i in range(shards)]
    for rc in dialogs.starmap(jobs):
        print("exit code", rc)


@app.local_entrypoint()
def main(prompts: str, gold: str, out: str, model: str = "Qwen/Qwen4-35B-A3B-FP8",
         serve_args: str = "--reasoning-parser qwen4", workers: int = 160) -> None:
    print("exit code", teach.remote(model, prompts, gold, out, serve_args, workers))
