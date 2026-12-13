"""v18's 4-bit build, scored end to end on one Modal H100: F16 GGUF -> imatrix (calib-v17.txt) -> Q4_K_M with
llama.cpp b12972 -> llama-server -> LongMemEval-500 through llamacpp_replies.py (the eval command's date tool and stop)
-> judge_replies.py with gpt-oss-120b. The F16 GGUF is uploaded to the volume first.

    python -m modal volume put halo-runs v18-F16.gguf /gguf/v18-F16.gguf
    python -m modal run --detach crag-memory/eval/modal_q4.py
"""

import pathlib
import subprocess
import time
import urllib.request

import modal

C = pathlib.Path(__file__).resolve().parents[1]
GGUF = "/mnt/halo/gguf"
BIN = "/llama.cpp/build/bin"

app = modal.App("cortex-v18-q4")
# llama.cpp b12972 builds against CUDA 12.4 (as for v17's 4-bit build); the judge runs on Halo's vLLM image.
llama_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "cmake", "build-essential")
    .run_commands(
        "git clone --depth 1 --branch b12972 https://github.com/ggml-org/llama.cpp /llama.cpp",
        "ln -s /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1"
        " && LIBRARY_PATH=/usr/local/cuda/lib64/stubs cmake -S /llama.cpp -B /llama.cpp/build -DGGML_CUDA=ON"
        " -DLLAMA_CURL=OFF -DCMAKE_CUDA_ARCHITECTURES=90"
        " -DCMAKE_EXE_LINKER_FLAGS='-Wl,-rpath-link,/usr/local/cuda/lib64/stubs -L/usr/local/cuda/lib64/stubs'"
        " && LIBRARY_PATH=/usr/local/cuda/lib64/stubs cmake --build /llama.cpp/build"
        " --target llama-server llama-imatrix llama-quantize -j 16")
    .pip_install("huggingface_hub")
)
judge_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0",
                              setup_dockerfile_commands=['RUN ln -sf "$(command -v python3)" /usr/local/bin/python'])
    .entrypoint([])
    .run_commands("python3 -m pip install --no-cache-dir grpclib")
    .env({"HF_HOME": "/mnt/halo/hf", "HF_HUB_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1"})
)
FILES = ("datetool.py", "openai_chat.py", "eval/memory_eval.py", "eval/llamacpp_replies.py", "eval/judge_replies.py")
for name in FILES:
    llama_image = llama_image.add_local_file(C / name, f"/w/crag-memory/{name}")
    judge_image = judge_image.add_local_file(C / name, f"/w/crag-memory/{name}")
llama_image = llama_image.add_local_file("D:/playground/halo-data/llamacpp/calib-v17.txt", "/w/calib-v17.txt")
volume = modal.Volume.from_name("halo-runs", version=2)


def sh(*args):
    subprocess.run(list(args), check=True, cwd="/w")


@app.function(image=llama_image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3 * 3600)
def generate() -> str:
    volume.reload()
    f16, imat = f"{GGUF}/v18-F16.gguf", f"{GGUF}/v18-imatrix.dat"
    q4 = f"{GGUF}/Ministral-3B-Cortex-v18-Q4_K_M.gguf"
    if not pathlib.Path(q4).exists():
        sh(f"{BIN}/llama-imatrix", "-m", f16, "-f", "/w/calib-v17.txt", "-o", imat, "-ngl", "99", "-c", "8192",
           "--chunks", "200")
        sh(f"{BIN}/llama-quantize", "--imatrix", imat, f16, q4, "Q4_K_M")
        volume.commit()
    size = pathlib.Path(q4).stat().st_size / 2**30
    work, replies = "/mnt/halo/memeval-v4", f"{GGUF}/lme-v18-q4-replies.jsonl"
    server = subprocess.Popen([f"{BIN}/llama-server", "-m", q4, "-ngl", "99", "-np", "16", "-c", str(16 * 50_176),
                               "-ctk", "q8_0", "-ctv", "q8_0", "--jinja", "-fa", "on", "--temp", "0", "--port", "8080"])
    try:
        for _ in range(300):
            try:
                if b"ok" in urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=5).read():
                    break
            except OSError:
                time.sleep(2)
        sh("python3", "crag-memory/eval/llamacpp_replies.py", "--bench", "lme", "--work", work, "--out", replies,
           "--workers", "16")
    finally:
        server.terminate()
        server.wait()
        volume.commit()
    return f"Q4_K_M {size:.2f} GiB"


@app.function(image=judge_image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3600)
def judge() -> str:
    volume.reload()
    out = subprocess.run(["python3", "crag-memory/eval/judge_replies.py", "--bench", "lme",
                          "--replies", f"{GGUF}/lme-v18-q4-replies.jsonl", "--tag", "lme-cortex-v18-q4",
                          "--work", "/mnt/halo/memeval-v4",
                          "--judge", "/mnt/halo/hf/hub/models--openai--gpt-oss-120b/snapshots/"
                          "b5c939de8f754692c1647ca79fbf85e8c1e70f8a"],
                         check=True, cwd="/w", capture_output=True, text=True).stdout
    volume.commit()
    return [line for line in out.splitlines() if line.startswith("{")][-1]


@app.local_entrypoint()
def main():
    print(generate.remote(), flush=True)
    print(judge.remote())
