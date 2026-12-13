# Submission

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-3B-Instruct-2512-BF16
- Best-use tracks: modal, nebius, openrouter
- Team lead: @WhitehatD
- Branch of the public fork that holds the final code: work

## What changed and why

Long-term memory for assistants usually means sending your history to a large model in the cloud. Cortex does it on the device: a 3B model small enough to run on a laptop with llama.cpp. Its 4-bit build is 2 GB and scores 404 of 500 on LongMemEval, as well as the full-size model's best run. I built it as the memory reader inside [crag](https://crag.sh), my local memory tool for coding agents. The base Ministral 3B gets 41.3% of LongMemEval wrong, and most of its misses are on dates, facts that changed over time, or facts spread over several sessions.

The biggest gain came from taking date arithmetic away from the model. When it needs to count days it writes a call like `<date>2023-05-22 - 14 days</date>`, and the harness fills in the result before it continues.

The training data is synthetic, because real chat logs don't come with correct answers. Each example starts from a timeline of an invented person's life, and the chats are written from that timeline, so I know the right answer to every question before any model answers it. DeepSeek V4.1 Flash and Qwen4-35B-A3B wrote the reasoning the model learns from, and I threw out every answer that didn't match. 20,432 examples are left. Each question also comes with a second one about the same chats that asks for something they never mention, so the model learns when "not in the history" is the right answer.

The model is built in two steps, both with Halo. v17 is one epoch of Halo's SFT script on one H200, averaged with the base at 0.6 (WiSE-FT). In about 88 of 500 LongMemEval replies, v17 kept recalculating a date after it already had the answer and never wrote one.

Cortex v18 fixes that with Halo's DPO trainer, on 3,715 preference pairs mined from v17's own replies to training prompts, at the point right after a date result: finishing is preferred over another calculation when the answer was already right (2,388 pairs), and another calculation over finishing when it was still wrong (1,327). LoRA rank 32, one epoch on 4×H200, adapter merged at half strength. I chose that strength on 1,124 held-out training-style chats, with no benchmark question: 807 right against v17's 806, and 26 calculation loops against 230. All the code is in `crag-memory/`; Halo itself is unchanged.

## Result

Every number below comes from the eval command and its judge, gpt-oss-120b at reasoning effort medium, which the command serves itself, so a rerun uses the same judge. The base and Cortex run through the same command and settings, date tool included: up to 16,384 new tokens, and the judge sees only the final answer. If a model repeats a date calculation or reaches 8, the tool turns off and the model must finish. Each side ran 3 times at temperature 0; the tables give means.

| Benchmark and question type | Questions | Base | Cortex |
|---|---|---|---|
| LongMemEval-500, correct | 500 | 58.7% | **79.5%** |
| LongMemEval-500, wrong | 500 | 41.3% | **20.5%** (50% fewer) |
| LongMemEval, outside the 200 used to pick checkpoints up to v15 | 300 | 63.6% | **80.9%** |
| LongMemEval knowledge-update | 78 | 57.7% | **92.3%** |
| LongMemEval temporal reasoning | 133 | 47.4% | **72.2%** |
| LongMemEval multi-session | 133 | 43.9% | **69.7%** |
| LongMemEval single-session preference | 30 | 56.7% | **63.3%** |
| LongMemEval single-session user | 70 | 84.8% | **91.0%** |
| LongMemEval single-session assistant | 56 | 91.1% | **96.4%** |
| LoCoMo-1540, correct | 1,540 | 65.4% | **74.8%** |
| LoCoMo temporal | 321 | 34.1% | **69.2%** |
| LoCoMo single-hop | 841 | 85.9% | **88.6%** |
| LoCoMo open-domain | 96 | 47.2% | 41.3% |
| LoCoMo multi-hop | 282 | 46.5% | **51.3%** |

Per run, LongMemEval is 294, 292 and 295 for the base and 404, 395 and 393 for Cortex, of which 265, 264, 266 and 390, 382, 381 finished without the stop. LoCoMo is 998, 1020 and 1005 against 1154, 1152 and 1148. Cortex writes a median of about 124 tokens per answer, the base about 64.

Other models, means of 3 LongMemEval runs out of 500, each in the setting that suits it. Through the same command: Qwen3-4B-Instruct-2507 348, granite-4.2-3b 308, gemma-4-E4B 308, Phi-4-mini 229. Cortex is the best of the models that answer directly. Thinking models at their model cards' settings (`crag-memory/eval/thinking_eval.py`, no date tool, up to 32,768 tokens): Ministral-3-3B-Reasoning-2512 357, and Qwen3.5-4B 438, which scores higher than Cortex but thinks for a median of about 1,700 tokens per answer. For context, the LongMemEval paper's oracle setting reports GPT-4o at 87.0% and Llama-3.1-70B at 74.4% with a GPT-4o judge, which is not a like-for-like comparison.

The gain holds up. The paired 95% interval for Cortex minus the base is 16.5 to 25.1 points on LongMemEval and 7.1 to 11.5 on LoCoMo. Prompting alone doesn't explain it: with the same date tool and two worked training examples in the prompt, the base reaches 62.1% (312, 312, 307).

The 4-bit build loses nothing measurable. The Q4_K_M GGUF (2.0 GB) on llama.cpp scored 404 of 500 on LongMemEval through the same command and judge, 389 of them without the stop, matching the full-size model's best run.

General ability (lm-evaluation-harness 0.4.13), base against Cortex: GSM8K 85.75 / 83.78, MMLU-Pro 47.61 / 45.88, ARC-Challenge 83.79 / 85.58, IFEval 44.55 / 49.72.

## Judge and test-set use

I picked the judge with a rule written down before testing any candidate: the open model that agrees most often with gpt-5.4-mini and DeepSeek V4.1 Flash on the 5,601 saved LongMemEval replies where those two agree. gpt-oss-120b at effort medium agreed on 98.1%, at effort low on 97.5%. Verdicts: `crag-memory/results/eval-command/judge-selection.jsonl`.

The data generators never read LongMemEval or LoCoMo. MinHash similarity over 5-word shingles between every training example and every test question (`crag-memory/eval/contamination.py`) peaks at 0.0. LongMemEval did shape development: up to v15 I picked checkpoints on 200 of its questions, v16's data targeted the types weak on all 500, and v17's merge weight was checked on all 500. The v18 fix used no benchmark question. The full account is in the manifest's notes.

## How to reproduce

```bash
docker run --rm --gpus all --ipc=host -v "$PWD:/w" -w /w --entrypoint python3 public.ecr.aws/whitecircle/halo:vllm-0.32.0 crag-memory/eval/memory_eval.py --model WhitehatD/Ministral-3B-Cortex --bench lme --seed 0 --work /tmp/memory-eval
```

It needs one H100 80 GB and takes about 8 minutes, plus a one-time download of gpt-oss-120b. Pass `--model mistralai/Ministral-3-3B-Instruct-2512-BF16` for the base and `--bench locomo` for LoCoMo. Training: `crag-memory/configs/ministral3-3b-memory-sft-v17.yaml` (SFT), then `crag-memory/configs/ministral3-3b-stop-dpo.yaml` (DPO, `crag-memory/modal_stop_dpo.py`).

## What it builds on

The base model Ministral-3-3B-Instruct-2512, LongMemEval (Wu et al. 2024) and its judge prompts, LoCoMo (Maharana et al. 2024), Mem0's LoCoMo judge prompt, WiSE-FT (Wortsman et al. 2022), the unanswerable-twin idea of FactGuard (arXiv 2504.05607), UltraChat 200k, GoLongRL for the RL experiments that did not reach the final model, DeepSeek V4.1 Flash and Qwen4-35B-A3B as data generators, vLLM, llama.cpp and lm-evaluation-harness. The full list is `builds_on` in the manifest.

## Limits

LongMemEval's oracle setting gives the reader only the sessions that hold the evidence, so retrieval over a much larger history is not tested. The model is tested in English only. A larger thinking model, Qwen3.5-4B, scores higher at many more tokens. On LoCoMo, open-domain questions got worse, and most of the gain came from temporal questions. Single-session preference and multi-session are now the weakest types on LongMemEval. GSM8K dropped 2.0 points and MMLU-Pro 1.7.

## Acknowledgment

- Rules read and accepted by: @WhitehatD, 2026-12-01
