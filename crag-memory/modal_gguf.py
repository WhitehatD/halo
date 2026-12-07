"""Export a checkpoint's text model to GGUF and quantize it (Q4_K_M by default) on Modal, CPU only.

The result is written beside the checkpoint as <checkpoint>-<quant>.gguf, ready for llama.cpp or Ollama.

  python -m modal run crag-memory/modal_gguf.py --model /mnt/halo/checkpoints/<run>/checkpoint-N
  python -m modal volume get halo-runs /checkpoints/<run>/checkpoint-N-Q4_K_M.gguf <local dir>
"""

import pathlib
import subprocess

import modal

LLAMA_CPP_TAG = "b12972"
app = modal.App("crag-memory-gguf")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential", "cmake")
    .run_commands(
        f"git clone --depth 1 --branch {LLAMA_CPP_TAG} https://github.com/ggml-org/llama.cpp /llama.cpp",
        "pip install -r /llama.cpp/requirements/requirements-convert_hf_to_gguf.txt",
        # Halo saves with transformers 5, whose tokenizer_config names a class older releases cannot load
        "pip install -U 'transformers>=5.0'",
        "cmake -S /llama.cpp -B /llama.cpp/build -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF"
        " && cmake --build /llama.cpp/build --target llama-quantize -j 8",
    )
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, cpu=8, memory=32768, volumes={"/mnt/halo": volume}, timeout=3600)
def export(model: str, quant: str) -> str:
    src = pathlib.Path(model)
    out = src.parent / f"{src.name}-{quant}.gguf"
    # F16 is kept as the export itself: an imatrix quantization has to start from it, not from a quantized file.
    f16 = out if quant == "F16" else pathlib.Path("/tmp") / f"{src.name}-f16.gguf"
    subprocess.run(["python", "/llama.cpp/convert_hf_to_gguf.py", str(src), "--outtype", "f16", "--outfile", str(f16)],
                   check=True)
    if quant != "F16":
        subprocess.run(["/llama.cpp/build/bin/llama-quantize", str(f16), str(out), quant], check=True)
    volume.commit()
    return f"{out} ({out.stat().st_size / 2**30:.2f} GiB)"


@app.local_entrypoint()
def main(model: str, quant: str = "Q4_K_M") -> None:
    print(export.remote(model, quant))
