"""General-ability regression check: lm-evaluation-harness 0.4.13 (vLLM backend, chat template) on one checkpoint,
the same tasks and settings that measured the base and v17.

    python -m modal run crag-memory/eval/modal_regress.py --model /mnt/halo/checkpoints/<run> --tag <name>
"""

import subprocess

import modal

TASKS = "ifeval,gsm8k_cot_llama,mmlu_pro,arc_challenge_chat"

app = modal.App("regression-check")
image = (
    modal.Image.from_registry("vllm/vllm-openai:v0.32.0",
                              setup_dockerfile_commands=['RUN ln -sf "$(command -v python3)" /usr/local/bin/python'])
    .entrypoint([])
    .pip_install("lm-eval[ifeval,vllm]==0.4.13", "langdetect", "immutabledict")
    .env({"HF_HOME": "/mnt/halo/hf", "HF_ALLOW_CODE_EVAL": "1"})
)
volume = modal.Volume.from_name("halo-runs", version=2)


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3 * 3600)
def run(model: str, tag: str) -> str:
    cmd = ["lm_eval", "--model", "vllm", "--model_args",
           f"pretrained={model},max_model_len=8192,gpu_memory_utilization=0.85,seed=0",
           "--tasks", TASKS, "--apply_chat_template", "--fewshot_as_multiturn", "--batch_size", "auto",
           "--seed", "0", "--output_path", f"/mnt/halo/regress/{tag}",
           "--gen_kwargs", "temperature=0,max_gen_toks=2048"]
    p = subprocess.run(cmd, capture_output=True, text=True)
    volume.commit()
    out = p.stdout
    return tag + "\n" + out[out.find("|"):][-6000:] + ("\nSTDERR " + p.stderr[-2000:] if p.returncode else "")


@app.local_entrypoint()
def main(model: str, tag: str):
    print(run.remote(model, tag))
