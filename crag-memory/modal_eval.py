"""Score a model on memory-QA items on Modal: one container serves it with vLLM and runs eval/run_eval.py.

  python -m modal volume put halo-runs <local eval.jsonl> /data/crag-memory/eval.jsonl
  python -m modal run crag-memory/modal_eval.py --model mistralai/Ministral-3-3B-Instruct-2512-BF16 --tag base
  python -m modal run crag-memory/modal_eval.py --model /mnt/halo/checkpoints/ministral3-3b-memory-sft --tag sft
"""

import json
import pathlib
import subprocess
import time
import urllib.request

import modal

HERE = pathlib.Path(__file__).parent
app = modal.App("crag-memory-eval")
image = (
    modal.Image.from_registry("vllm/vllm-openai:v0.32.0",
                              setup_dockerfile_commands=["RUN ln -sf \"$(command -v python3)\" /usr/local/bin/python"])
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf"})
    .add_local_dir(HERE / "eval", "/crag/eval")
    .add_local_file(HERE / "openai_chat.py", "/crag/openai_chat.py")
    .add_local_file(HERE / "datetool.py", "/crag/datetool.py")
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _wait_ready(proc: subprocess.Popen, url: str, timeout: float = 1800) -> None:
    start = time.time()
    while time.time() - start < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited with code {proc.returncode} before it was ready")
        try:
            with urllib.request.urlopen(url, timeout=5):
                return
        except OSError:
            time.sleep(5)
    raise TimeoutError("vLLM did not become ready")


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3 * 3600)
def evaluate(model: str, tag: str, items: str, seeds: str, max_tokens: int, date_tool: bool = False) -> dict:
    out_dir = pathlib.Path("/mnt/halo/results") / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    server = subprocess.Popen(["vllm", "serve", model, "--served-model-name", "m", "--max-model-len", "16384",
                               "--port", "8000"])
    try:
        _wait_ready(server, "http://127.0.0.1:8000/v1/models")
        summaries = {}
        for seed in seeds.split(","):
            res = subprocess.run(["python", "/crag/eval/run_eval.py", "--items", items, "--model", "m",
                                  "--base_url", "http://127.0.0.1:8000/v1", "--seed", seed,
                                  "--temperature", "0.0" if seed == "0" else "0.7", "--max_tokens", str(max_tokens),
                                  "--workers", "32", "--out", str(out_dir / f"seed{seed}.jsonl"),
                                  *(["--date_tool"] if date_tool else [])],
                                 capture_output=True, text=True, check=True)
            summaries[seed] = json.loads(res.stdout)
        (out_dir / "summary.json").write_text(json.dumps(summaries, indent=2))
        volume.commit()
        return summaries
    finally:
        server.terminate()


@app.local_entrypoint()
def main(model: str, tag: str, items: str = "/mnt/halo/data/crag-memory/eval.jsonl", seeds: str = "0",
         max_tokens: int = 2048, date_tool: bool = False) -> None:
    summaries = evaluate.remote(model, tag, items, seeds, max_tokens, date_tool)
    for seed, s in summaries.items():
        print(f"seed {seed}: accuracy {s['accuracy']}  n {s['n']}  no_answer {s['no_answer_line']}  "
              f"tokens out {s['tokens_out']}")
        print("   ", {k: v["accuracy"] for k, v in s["by_type"].items()})
