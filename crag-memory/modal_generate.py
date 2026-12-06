"""Generate replies for chat prompts on Modal with vLLM, one container per model, all models in parallel.

Prompts are rows {"id", "messages"}; replies come back as rows {"id", "model", "reply", "usage"} for grading
elsewhere (LongMemEval needs an LLM judge, which runs locally).

  python -m modal run crag-memory/modal_generate.py --prompts <local.jsonl> --out <local.jsonl> \
      --models mistralai/Ministral-3-3B-Instruct-2512-BF16,/mnt/halo/checkpoints/ministral3-3b-memory-sft
"""

import json
import pathlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import modal

HERE = pathlib.Path(__file__).parent
app = modal.App("crag-memory-generate")
image = (
    modal.Image.from_registry("vllm/vllm-openai:v0.32.0",
                              setup_dockerfile_commands=["RUN ln -sf \"$(command -v python3)\" /usr/local/bin/python"])
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf"})
    .add_local_file(HERE / "openai_chat.py", "/crag/openai_chat.py")
    .add_local_file(HERE / "datetool.py", "/crag/datetool.py")
    .add_local_file(HERE / "modal_eval.py", "/crag/modal_eval.py")
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=2 * 3600, max_containers=4)
def generate(model: str, rows: list, max_tokens: int, max_len: int, samples: int = 1,
             temperature: float = 0.0, date_tool: bool = False) -> list:
    sys.path.insert(0, "/crag")
    from modal_eval import _wait_ready
    from openai_chat import chat, chat_with_dates

    # A Halo export ships config.json alone, where vLLM applies no llama-4 query scale; Ministral 3 scales queries
    # from position 16,384, so a window past it needs the scale set on the text config (a Hub repo id carries it).
    scale = ["--hf-overrides", json.dumps({"text_config": {"llama_4_scaling": {
        "original_max_position_embeddings": 16384, "beta": 0.1}}})] if model.startswith("/") else []
    server = subprocess.Popen(["vllm", "serve", model, "--served-model-name", "m", "--max-model-len", str(max_len),
                               "--port", "8000", *scale])
    try:
        _wait_ready(server, "http://127.0.0.1:8000/v1/models")

        def one(job):
            row, k = job
            try:
                ask = chat_with_dates if date_tool else chat
                reply, usage = ask("http://127.0.0.1:8000/v1", "m", row["messages"], "x", max_tokens=max_tokens,
                                   temperature=temperature, seed=k)
            except Exception as e:  # noqa: BLE001 - one failed row must not lose the batch
                reply, usage = "", {"error": str(e)[:300]}
            return {"id": row["id"], "sample": k, "model": model, "reply": reply, "usage": usage}

        with ThreadPoolExecutor(64) as pool:
            return list(pool.map(one, [(r, k) for r in rows for k in range(samples)]))
    finally:
        server.terminate()


@app.local_entrypoint()
def main(prompts: str, out: str, models: str, max_tokens: int = 2048, max_len: int = 65536, samples: int = 1,
         temperature: float = 0.0, shards: int = 1, date_tool: bool = False) -> None:
    """--shards N splits the prompts of each model over N containers; --date-tool runs the model's <date> calls."""
    rows = [json.loads(line) for line in open(prompts, encoding="utf-8")]
    names = models.split(",")
    jobs = [(m, rows[i::shards], max_tokens, max_len, samples, temperature, date_tool)
            for m in names for i in range(shards)]
    with open(out, "w", encoding="utf-8") as f:
        for result in generate.starmap(jobs):
            for r in result:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(result[0]["model"] if result else "?", len(result), "replies,",
                  sum(1 for r in result if not r["reply"]), "empty")
