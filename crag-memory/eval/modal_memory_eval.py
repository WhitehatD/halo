"""The public eval command (memory_eval.py), unchanged, on Halo's vLLM image: one H100 per (model, bench, seed) job,
replies and verdicts written to the halo-runs volume under /mnt/halo/memeval-v4.

    python -m modal run --detach crag-memory/eval/modal_memory_eval.py --jobs "<model> lme 0;<model> locomo 1;..."
"""

import pathlib
import subprocess
import time

import modal

HERE = pathlib.Path(__file__).resolve().parents[1]
WORK = "/mnt/halo/memeval-v4"

app = modal.App("memory-eval-v4")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0",
                              setup_dockerfile_commands=['RUN ln -sf "$(command -v python3)" /usr/local/bin/python'])
    .entrypoint([])
    .run_commands("python3 -m pip install --no-cache-dir grpclib")
    .env({"HF_HOME": "/mnt/halo/hf", "VLLM_NO_USAGE_STATS": "1"})
)
for name in ("eval/memory_eval.py", "openai_chat.py", "datetool.py", "eval/fewshot_v17_train.json"):
    image = image.add_local_file(HERE / name, f"/w/crag-memory/{name}")
volume = modal.Volume.from_name("halo-runs", version=2)


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=5 * 3600, max_containers=6)
def run(job: str) -> str:
    model, bench, seed, *extra = job.split()
    started = time.time()
    p = subprocess.run(["python3", "crag-memory/eval/memory_eval.py", "--model", model, "--bench", bench,
                        "--seed", seed, "--work", WORK, *extra], capture_output=True, text=True, cwd="/w")
    volume.commit()
    summary = [line for line in p.stdout.splitlines() if line.startswith('{"protocol"')]
    return (f"JOB {job} MIN {(time.time() - started) / 60:.1f} RC {p.returncode} "
            f"{summary[-1] if summary else p.stderr[-1500:]}")


@app.local_entrypoint()
def main(jobs: str):
    for out in run.map(jobs.split(";"), return_exceptions=True):
        print(out, flush=True)
