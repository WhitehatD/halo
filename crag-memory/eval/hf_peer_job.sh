#!/usr/bin/env bash
# One compared model through the public eval command on Hugging Face Jobs, 3 runs at temperature 0, same settings as
# base and Cortex. Code and results live in a private dataset repo ($REPO): code/ in, results/<model>/ out.
#   hf jobs run --flavor h200 --secrets HF_TOKEN -e MODEL=<id> -e REPO=<repo> -e BENCH=lme \
#     public.ecr.aws/whitecircle/halo:vllm-0.32.0 bash -c "$(cat hf_peer_job.sh)"
set -euo pipefail
mkdir -p /w /work
cd /w
python3 - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download(os.environ["REPO"], repo_type="dataset", allow_patterns="code/*", local_dir="/w")
PY
for seed in ${SEEDS:-0 1 2}; do
  python3 code/crag-memory/eval/memory_eval.py --model "$MODEL" --bench "${BENCH:-lme}" --seed "$seed" --work /work ${LIMIT:+--limit "$LIMIT"} \
    2>&1 | grep -vE '"POST /v1|INFO:  ' | tail -40
done
python3 - <<'PY'
import os, re
from huggingface_hub import upload_folder
tag = re.sub(r"[^A-Za-z0-9]+", "_", os.environ["MODEL"])
upload_folder(repo_id=os.environ["REPO"], repo_type="dataset", folder_path="/work",
              path_in_repo=f"results/{os.environ.get('BENCH', 'lme')}/{tag}", allow_patterns=["*.jsonl", "*.json"])
print("UPLOADED", tag)
PY
