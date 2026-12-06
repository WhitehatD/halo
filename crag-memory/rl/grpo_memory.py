"""Online GRPO for the memory reader: Halo's RLVR script with date-tool rollouts and a reward graded by code.

Rollouts run the date tool inside generation, as crag runs it: the policy writes `<date>EXPR</date>`, the server
stops there, the tool's ` = RESULT` line is appended as tokens the policy did not sample (masked out of the loss
and the importance ratio through TRL's `env_mask`), and generation continues. The reward grades the final
'Answer:' line against the item's computed gold (eval/grade.py): 1 right, 0 wrong; a GoLongRL item gets its task's own
score (rl/golong.py). A reply with no answer area (a reply cut at the budget included, which the config scores rather
than masks) or one that repeats a date call it already has the result of gets -0.5. A looping reply is thus ranked below a wrong one.

  torchrun --nproc_per_node=1 crag-memory/rl/grpo_memory.py <config.yaml> --vllm_server_host=<host>
"""

import collections
import json
import math
import os
import pathlib
import re
import sys
from concurrent.futures import ThreadPoolExecutor

from accelerate.utils import broadcast_object_list, gather_object

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "eval"))
os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")

from datetool import CLOSE, MAX_CALLS, OPEN, evaluate  # noqa: E402
from golong import score as golong_score  # noqa: E402
from grade import final_answer, grade  # noqa: E402

import scripts.training.grpo.online as online_script  # noqa: E402
from halo.entrypoints.script import with_distributed_teardown  # noqa: E402

NO_ANSWER_REWARD = -0.5
REPEATS_ALLOWED = 1  # the same expression may be called twice (a re-check), not more


def _complete(client, ids: list[int], max_tokens: int, temperature: float) -> tuple[list[int], list[float]]:
    """One sampled segment continuing `ids`, stopping after a closing date tag or at the end of the reply."""
    body = {"prompt": [ids], "n": 1, "temperature": temperature, "top_p": 1.0, "top_k": 0, "min_p": 0.0,
            "repetition_penalty": 1.0, "max_tokens": max_tokens, "logprobs": 1, "return_token_ids": True,
            "stop": [CLOSE], "include_stop_str_in_output": True}
    choice = client.request("POST", "/v1/completions", retry=False, timeout=client._generation_timeout,
                            json=body).json()["choices"][0]
    out = list(choice["token_ids"])
    lps = [math.nan if v is None else v for v in (choice.get("logprobs") or {}).get("token_logprobs") or []]
    return out, (lps + [math.nan] * len(out))[: len(out)]


def _tool_text(segment: str) -> str | None:
    """The tool's line for a segment that closed a date call, or None when the segment made no call."""
    at = segment.rfind(OPEN)
    end = segment.find(CLOSE, at + len(OPEN)) if at >= 0 else -1
    if end < 0:
        return None
    tail = segment[end + len(CLOSE):]
    result = evaluate(segment[at + len(OPEN):end])
    if tail == "":
        return f" = {result}\n"
    if tail.strip() == "=":  # the closing token also carried the '=' sign
        return ("" if tail.endswith(" ") else " ") + f"{result}\n"
    return None


def _rollout_one(client, tokenizer, prompt_ids: list[int], budget: int, temperature: float):
    ids, lps, mask, calls = [], [], [], 0
    while len(ids) < budget:
        seg, seg_lps = _complete(client, prompt_ids + ids, budget - len(ids), temperature)
        ids += seg
        lps += seg_lps
        mask += [1] * len(seg)
        text = tokenizer.decode(seg, skip_special_tokens=False)
        inject = _tool_text(text) if calls < MAX_CALLS and seg and seg[-1] not in (tokenizer.eos_token_id,) else None
        if inject is None:
            break
        tool_ids = tokenizer(inject, add_special_tokens=False)["input_ids"][: budget - len(ids)]
        ids += tool_ids
        lps += [math.nan] * len(tool_ids)
        mask += [0] * len(tool_ids)
        calls += 1
    return ids, lps, mask, calls


def date_tool_rollout(prompts: list, trainer) -> dict:
    """COLLECTIVE. TRL's rollout_func: one completion per prompt entry (the sampler already repeats each prompt
    num_generations times), generated on the main process, which alone holds the server client."""
    prompt_ids, _, _ = trainer._tokenize_prompts(prompts)
    everyone = gather_object([prompt_ids])
    payload = [None]
    if trainer.accelerator.is_main_process:
        client = trainer.vllm_generation.vllm_client
        tokenizer = trainer._tokenizer
        budget, temperature = trainer.max_completion_length, trainer.temperature
        flat = [p for rank in everyone for p in rank]
        with ThreadPoolExecutor(64) as pool:
            done = list(pool.map(lambda p: _rollout_one(client, tokenizer, p, budget, temperature), flat))
        split, at = [], 0
        for rank in everyone:
            split.append(done[at:at + len(rank)])
            at += len(rank)
        payload = [split]
    broadcast_object_list(payload, from_process=0)
    mine = payload[0][trainer.accelerator.process_index]
    return {"prompt_ids": prompt_ids, "completion_ids": [m[0] for m in mine], "logprobs": [m[1] for m in mine],
            "env_mask": [m[2] for m in mine], "date_calls": [m[3] for m in mine]}


def _loops(text: str) -> bool:
    """True when a date expression is called more than REPEATS_ALLOWED + 1 times in one reply."""
    calls = collections.Counter(" ".join(e.split()) for e in re.findall(re.escape(OPEN) + r"(.*?)" + re.escape(CLOSE), text))
    return any(n > REPEATS_ALLOWED + 1 for n in calls.values())


def _reward(text: str, gold: dict) -> float:
    if _loops(text):
        return NO_ANSWER_REWARD
    if "golong" in gold:
        got = golong_score(gold["golong"], text)
        return NO_ANSWER_REWARD if got is None else got
    if final_answer(text) is None:
        return NO_ANSWER_REWARD
    if grade(text, gold):
        return 1.0
    return _near_count(final_answer(text), gold)


def _near_count(answer: str, gold: dict) -> float:
    """Partial credit for a count or amount that misses: 0.75 per unit of distance for a small integer count, 0
    elsewhere, so a reply that finds 4 of 5 mentions outranks one that finds 1."""
    if gold.get("type") != "number":
        return 0.0
    want = float(gold["value"])
    m = re.search(r"-?\d+(?:\.\d+)?", answer.replace(",", ""))
    if m is None or want != int(want) or abs(want) > 50:
        return 0.0
    off = abs(float(m.group(0)) - want)
    return 0.75 ** off if off == int(off) and off <= 3 else 0.0


def memory_reward(completions: list, answer: list, **kwargs) -> list[float]:
    """A memory item: 1 when the final 'Answer:' line matches the computed gold, else 0. A GoLongRL item: its task's
    own score in [0, 1]. Either: -0.5 for a reply with no answer area or one that loops on a date call."""
    rewards = []
    for completion, gold in zip(completions, answer, strict=True):
        text = completion if isinstance(completion, str) else completion[-1]["content"]
        rewards.append(_reward(text, json.loads(gold)))
    return rewards


class MemoryGRPOTrainer(online_script.DistributedOnlineGRPOTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, rollout_func=date_tool_rollout, **kwargs)


def _memory_reward_functions(*args, **kwargs):
    return [memory_reward], [1.0]


if __name__ == "__main__":
    online_script.DistributedOnlineGRPOTrainer = MemoryGRPOTrainer
    online_script.build_trl_reward_functions = _memory_reward_functions
    with_distributed_teardown(online_script.main)()
