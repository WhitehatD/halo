"""Check that --hf-overrides puts Ministral 3's llama-4 query scale on vLLM's config.json route.

Serves the Hub release twice on one GPU, once on its params.json route (which applies the scale) and once on the
config.json route with the override, and compares the prompt log-probs of one long row past position 16,384. Matching
log-probs mean a Halo export served with the override reads long prompts as the release does.

  hf jobs run --flavor h200 public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 -- python3 scale_check.py
"""

import json
import subprocess
import time
import urllib.request

MODEL = "mistralai/Ministral-3-3B-Instruct-2512-BF16"
SCALE = json.dumps({"text_config": {"llama_4_scaling": {"original_max_position_embeddings": 16384, "beta": 0.1}}})
ROUTES = {
    "params.json": ["--config-format", "mistral", "--load-format", "mistral", "--tokenizer-mode", "mistral"],
    "config.json + override": ["--config-format", "hf", "--load-format", "hf", "--tokenizer-mode", "hf",
                               "--hf-overrides", SCALE],
    "config.json": ["--config-format", "hf", "--load-format", "hf", "--tokenizer-mode", "hf"],
}


def _post(body: dict) -> dict:
    req = urllib.request.Request("http://127.0.0.1:8000/v1/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=600).read())


def main() -> None:
    ids = [(7 * i + 1000) % 120000 + 1000 for i in range(20480)]
    got = {}
    for name, flags in ROUTES.items():
        server = subprocess.Popen(["vllm", "serve", MODEL, "--served-model-name", "m", "--max-model-len", "24576",
                                   "--port", "8000", *flags])
        try:
            for _ in range(240):
                try:
                    urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=5)
                    break
                except OSError:
                    time.sleep(5)
            out = _post({"model": "m", "prompt": [ids], "max_tokens": 1, "prompt_logprobs": 0})
            lps = out["choices"][0]["prompt_logprobs"]
            got[name] = [next(iter(d.values()))["logprob"] if d else None for d in lps]
        finally:
            server.terminate()
            server.wait()
    ref = got["params.json"]
    for name, lps in got.items():
        for lo, hi in ((1, 16384), (16384, 20480)):
            gaps = [abs(a - b) for a, b in zip(ref[lo:hi], lps[lo:hi], strict=True) if a is not None and b is not None]
            print(f"{name:24s} positions {lo}-{hi}: mean gap to params.json {sum(gaps) / len(gaps):.4f}", flush=True)


if __name__ == "__main__":
    main()
