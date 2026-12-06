"""Replies for chat prompts from checkpoints on a Hugging Face bucket, inside a Hugging Face Job on Halo's vLLM image.

Each model is served in turn by vLLM on this job's GPU; replies are written as rows {"id", "model", "reply", "usage"},
the shape modal_generate.py writes, for grading elsewhere.

  hf jobs run --flavor h200 -v hf://buckets/<user>/halo-runs:/outputs public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 \
    -- python3 /outputs/code/crag-memory/hf_generate.py --prompts /outputs/data/p.jsonl --out /outputs/eval/o.jsonl \
       --models /outputs/checkpoints/a,/outputs/checkpoints/b --date-tool
"""

import argparse
import json
import pathlib
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from openai_chat import chat, chat_with_dates  # noqa: E402

URL = "http://127.0.0.1:8000/v1"


def _wait_ready(server: subprocess.Popen, timeout: float = 1200) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vLLM exited with code {server.returncode} before it was ready")
        try:
            urllib.request.urlopen(URL + "/models", timeout=5)
            return
        except OSError:
            time.sleep(5)
    raise TimeoutError("vLLM was not ready in time")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--models", required=True, help="comma-separated checkpoint paths or Hub ids")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--max-len", type=int, default=32768)
    parser.add_argument("--date-tool", action="store_true")
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()
    # A Halo export ships config.json alone, where vLLM applies no llama-4 query scale; Ministral 3 scales queries from
    # position 16,384, so a window past it needs the scale set on the text config.
    scale = json.dumps({"text_config": {"llama_4_scaling": {"original_max_position_embeddings": 16384, "beta": 0.1}}})

    rows = [json.loads(line) for line in open(args.prompts, encoding="utf-8")]
    ask = chat_with_dates if args.date_tool else chat
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for model in args.models.split(","):
            server = subprocess.Popen(["vllm", "serve", model, "--served-model-name", "m",
                                       "--max-model-len", str(args.max_len), "--port", "8000", "--hf-overrides", scale,
                                       "--enable-prefix-caching"])
            try:
                _wait_ready(server)

                def one(job: tuple[dict, int]) -> dict:
                    row, k = job
                    try:
                        reply, usage = ask(URL, "m", row["messages"], "x", max_tokens=args.max_tokens,
                                           temperature=args.temperature, seed=k)
                    except Exception as err:  # noqa: BLE001 - one failed row must not lose the batch
                        reply, usage = "", {"error": str(err)[:300]}
                    return {"id": row["id"], "sample": k, "model": model, "reply": reply, "usage": usage}

                with ThreadPoolExecutor(128) as pool:
                    for r in pool.map(one, [(row, k) for row in rows for k in range(args.samples)]):
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                fh.flush()
                print(model, len(rows), "replies", flush=True)
            finally:
                server.terminate()
                server.wait()


if __name__ == "__main__":
    main()
