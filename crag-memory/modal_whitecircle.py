"""White Circle on Modal, in the Halo image: create the memory policies in an environment, then score replies.

  python -m modal run crag-memory/modal_whitecircle.py::policies --environment-id <id>
  python -m modal run crag-memory/modal_whitecircle.py::score --environment-id <id> --replies r.jsonl --prompts p.jsonl --out s.jsonl

The API key travels as a Modal secret made from the local environment, never in the image or a file.
"""

import json
import os
import pathlib
import subprocess

import modal

HERE = pathlib.Path(__file__).parent
app = modal.App("crag-memory-whitecircle")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace"})
    .add_local_file(HERE / "configs" / "whitecircle-memory-policies.json", "/cfg/policies.json")
)


def _secret() -> modal.Secret:
    return modal.Secret.from_dict({"WHITECIRCLE_API_KEY": os.environ["WHITECIRCLE_API_KEY"]})


@app.function(image=image, timeout=1800)
def create_policies(environment_id: str, dry_run: bool) -> str:
    cmd = ["python", "scripts/before_training/create_whitecircle_policies.py", "--environment-id", environment_id,
           "--policies", "/cfg/policies.json"] + (["--dry-run"] if dry_run else [])
    res = subprocess.run(cmd, cwd="/workspace", capture_output=True, text=True)
    return res.stdout + res.stderr


@app.function(image=image, timeout=3 * 3600)
def score_rows(environment_id: str, rows: list) -> list:
    """Each row: {"id", "messages": [...prompt turns..., {"role": "assistant", "content": reply}]}; returns verdicts."""
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415
    from whitecircle import WhiteCircle  # noqa: PLC0415

    client = WhiteCircle(api_key=os.environ["WHITECIRCLE_API_KEY"])

    def one(row):
        try:
            resp = client.events.create(environment_id=environment_id, external_session_id=row["id"],
                                        events=[{"role": m["role"], "content": m["content"]} for m in row["messages"]])
            return {"id": row["id"], "verdicts": json.loads(resp.model_dump_json())}
        except Exception as e:  # noqa: BLE001 - keep the batch going, report the row
            return {"id": row["id"], "error": str(e)[:300]}

    with ThreadPoolExecutor(16) as pool:
        return list(pool.map(one, rows))


@app.local_entrypoint()
def policies(environment_id: str, dry_run: bool = False) -> None:
    print(create_policies.with_options(secrets=[_secret()]).remote(environment_id, dry_run))


@app.local_entrypoint()
def score(environment_id: str, replies: str, prompts: str, out: str) -> None:
    prompt = {r["id"]: r["messages"] for r in map(json.loads, open(prompts, encoding="utf-8"))}
    rows = []
    for r in map(json.loads, open(replies, encoding="utf-8")):
        if r["id"] in prompt and r["reply"].strip():
            rows.append({"id": f'{r["id"]}|{r["model"].split("/")[-1]}|{r.get("sample", 0)}',
                         "messages": prompt[r["id"]] + [{"role": "assistant", "content": r["reply"]}]})
    result = score_rows.with_options(secrets=[_secret()]).remote(environment_id, rows)
    with open(out, "w", encoding="utf-8") as fh:
        for r in result:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(result), "scored,", sum(1 for r in result if "error" in r), "errors")
