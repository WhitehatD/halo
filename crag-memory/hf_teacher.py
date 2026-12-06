"""Teacher traces inside a Hugging Face Job: serve an open-weights teacher with vLLM on the job's GPU and run
datagen/teacher.py against it, so no hosted API (and no provider's output terms) is involved.

  hf jobs run --flavor h200 -v hf://buckets/<user>/halo-runs:/outputs vllm/vllm-openai:qwen4 -- \
    python3 /outputs/code/crag-memory/hf_teacher.py --model Qwen/Qwen4-35B-A3B-FP8 \
      --prompts /outputs/data/q4/prompts-0.jsonl --gold /outputs/data/q4/gold.jsonl --out /outputs/data/q4/traces-0.jsonl
"""

import argparse
import os
import pathlib
import subprocess
import sys
import time
import urllib.request

HERE = pathlib.Path(__file__).parent
URL = "http://127.0.0.1:8000/v1"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--job", choices=("teacher", "dialogs"), default="teacher",
                        help="teacher: traces for --prompts/--gold; dialogs: datagen/dialogs.py with --job_args")
    parser.add_argument("--prompts")
    parser.add_argument("--gold")
    parser.add_argument("--out")
    parser.add_argument("--job_args", default="", help="dialogs.py flags, space-separated")
    parser.add_argument("--serve_args", default="", help="extra vllm serve flags, space-separated")
    parser.add_argument("--workers", type=int, default=128)
    args = parser.parse_args()

    server = subprocess.Popen(["vllm", "serve", args.model, "--served-model-name", "teacher", "--port", "8000",
                               "--max-model-len", "65536", "--enable-prefix-caching", "--trust-remote-code",
                               *args.serve_args.split()])
    deadline = time.time() + 2400
    while True:
        if server.poll() is not None:
            raise SystemExit(f"vLLM exited with code {server.returncode} before it was ready")
        try:
            urllib.request.urlopen(URL + "/models", timeout=5)
            break
        except OSError:
            if time.time() > deadline:
                raise SystemExit("vLLM was not ready in time") from None
            time.sleep(10)
    os.environ["LOCAL_TEACHER_KEY"] = "x"
    try:
        if args.job == "dialogs":
            cmd = [str(HERE / "datagen" / "dialogs.py"), "--model", "teacher", "--base_url", URL,
                   "--workers", str(args.workers), *args.job_args.split()]
        else:
            cmd = [str(HERE / "datagen" / "teacher.py"), "--prompts", args.prompts, "--gold", args.gold,
                   "--out", args.out, "--model", "teacher", "--base_url", URL, "--api_key_env", "LOCAL_TEACHER_KEY",
                   "--date_tool", "--thinking", "--workers", str(args.workers)]
        rc = subprocess.run([sys.executable, *cmd], check=False).returncode
    finally:
        server.terminate()
        server.wait()
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
