# Submission

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-3B-Instruct-2512-BF16
- Best-use tracks: modal, nebius, openrouter, lovable
- Team lead: @WhitehatD
- Branch of the public fork that holds the final code: work

## What changed and why

Long-term memory for assistants usually means sending your history to a large model in the cloud. I wanted it to run on the device instead, so Cortex is a 3B model small enough for a laptop with llama.cpp. Its 4-bit build is 2 GB and scores 404 of 500 on LongMemEval, the same as the full-size model's best run. I built it as the memory reader inside [crag](https://crag.sh), my local memory tool for coding agents. The base Ministral 3B gets 41.3% of LongMemEval wrong, and most of those misses are about dates, facts that changed over time, or facts spread over several sessions.

The biggest gain came from taking date arithmetic away from the model. When it needs to count days, it writes a call like `<date>2023-05-22 - 14 days</date>` and the harness fills in the result before it carries on.

Real chat logs don't come with correct answers, so I made the training data myself. Each example starts from a timeline of an invented person's life, and the chats are written from that timeline, so I know the right answer to every question before any model sees it. DeepSeek V4.1 Flash and Qwen4-35B-A3B wrote out their reasoning for each question, and I kept only the answers that matched the timeline, which left 20,432 examples. Every question also has a twin about the same chats that asks for something they never mention, so the model learns when "not in the history" is the right answer.

Both training steps use Halo. v17 is one epoch of Halo's SFT script on one H200, averaged with the base at 0.6 (WiSE-FT). It had one bad habit. In about 88 of 500 LongMemEval replies it already had the right date and kept recalculating instead of answering.

Cortex v18 fixes that habit with Halo's DPO trainer. I took 3,715 moments from v17's own replies to training prompts, each one right after a date result came back. Where the answer was already right, finishing was marked as the better choice (2,388 pairs). Where it was still wrong, another calculation was (1,327 pairs). The update is a rank-32 LoRA trained for one epoch on 4×H200 and merged in at half strength. I picked that strength on 1,124 held-out training-style chats without touching a benchmark question. It scored 807 there against v17's 806, with 26 calculation loops instead of 230. All the code is in `crag-memory/`, and Halo itself is unchanged.

## Result

Every number below comes from the eval command, which serves its own judge (gpt-oss-120b at reasoning effort medium), so anyone who reruns it gets the same judge. The base and Cortex go through the same command with the same settings and the same date tool, up to 16,384 new tokens. The judge only sees the final answer. If a model repeats a date calculation or makes eight of them, the tool switches off and the model has to answer. Each model ran three times at temperature 0, and the table shows the means.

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

Run by run, the base got 294, 292 and 295 of 500 on LongMemEval and Cortex got 404, 395 and 393. Of Cortex's right answers, 390, 382 and 381 came without the tool being switched off (265, 264 and 266 for the base). On LoCoMo the base got 998, 1020 and 1005 of 1,540 and Cortex got 1154, 1152 and 1148. Cortex writes a median of about 124 tokens per answer and the base about 64.

I also ran six other small models on LongMemEval, three times each, every one in the setting that suits it best. The ones that answer directly went through the same command as Cortex and scored 348 (Qwen3-4B-Instruct-2507), 308 (granite-4.2-3b), 308 (gemma-4-E4B) and 229 (Phi-4-mini), so Cortex is the best of that group. The two thinking models ran with their model cards' settings, thinking on, no date tool and up to 32,768 tokens (`crag-memory/eval/thinking_eval.py`). Ministral-3-3B-Reasoning-2512 scored 357. Qwen3.5-4B scored 438, higher than Cortex, but it thinks for a median of about 1,700 tokens per answer. For a rough sense of scale, the LongMemEval paper reports GPT-4o at 87.0% and Llama-3.1-70B at 74.4% in the same oracle setting, though with a GPT-4o judge, so those numbers aren't directly comparable.

The gain is well outside the noise. The paired 95% interval for Cortex minus the base is 16.5 to 25.1 points on LongMemEval and 7.1 to 11.5 on LoCoMo. A better prompt doesn't get you there either. Given the same date tool and two worked examples from the training data, the base only reaches 62.1% (312, 312 and 307).

Shrinking the model to 4 bits cost nothing I could measure. The Q4_K_M GGUF is 2.0 GB, and on llama.cpp with the same command and judge it got 404 of 500 on LongMemEval in one run, the same as the full-size model's best.

On general ability (lm-evaluation-harness 0.4.13), Cortex scores 83.78 on GSM8K against the base's 85.75, 45.88 on MMLU-Pro against 47.61, 85.58 on ARC-Challenge against 83.79, and 49.72 on IFEval against 44.55.

## Judge and test-set use

Before testing any candidate judge, I wrote down how I would pick one. During development I had saved 5,601 LongMemEval replies on which gpt-5.4-mini and DeepSeek V4.1 Flash gave the same verdict, and the winner would be the open model that agreed with them most often. gpt-oss-120b agreed on 98.1% at effort medium and 97.5% at effort low. The verdicts are in `crag-memory/results/eval-command/judge-selection.jsonl`.

The data generators never saw LongMemEval or LoCoMo. I compared every training example with every test question using MinHash similarity over 5-word chunks (`crag-memory/eval/contamination.py`), and the highest similarity was 0.0. LongMemEval did guide development, though. Up to v15 I picked checkpoints on 200 of its questions, v16's data went after the question types that were weak across all 500, and v17's merge weight was checked on all 500. The v18 fix used no benchmark question at all. The manifest's notes have the full account.

## How to reproduce

```bash
docker run --rm --gpus all --ipc=host -v "$PWD:/w" -w /w --entrypoint python3 public.ecr.aws/whitecircle/halo:vllm-0.32.0 crag-memory/eval/memory_eval.py --model WhitehatD/Ministral-3B-Cortex --bench lme --seed 0 --work /tmp/memory-eval
```

It needs one H100 80 GB and takes about 8 minutes, plus a one-time download of gpt-oss-120b. Pass `--model mistralai/Ministral-3-3B-Instruct-2512-BF16` to score the base and `--bench locomo` to run LoCoMo. To retrain, the SFT step uses `crag-memory/configs/ministral3-3b-memory-sft-v17.yaml` and the DPO step uses `crag-memory/configs/ministral3-3b-stop-dpo.yaml`, launched by `crag-memory/modal_stop_dpo.py`.

## What it builds on

The base model Ministral-3-3B-Instruct-2512, LongMemEval (Wu et al. 2024) and its judge prompts, LoCoMo (Maharana et al. 2024), Mem0's LoCoMo judge prompt, WiSE-FT (Wortsman et al. 2022), the unanswerable-twin idea of FactGuard (arXiv 2504.05607), UltraChat 200k, GoLongRL for the RL experiments that did not reach the final model, DeepSeek V4.1 Flash and Qwen4-35B-A3B as data generators, vLLM, llama.cpp and lm-evaluation-harness. The full list is `builds_on` in the manifest.

## Limits

LongMemEval's oracle setting only gives the model the sessions that hold the evidence, so I haven't tested finding facts in a much larger history. The model was trained and tested in English only. Qwen3.5-4B, a slightly larger thinking model, scores higher, though it writes far more tokens per answer. On LoCoMo, open-domain questions got worse, and most of the gain there came from date questions. Single-session preference and multi-session are now the weakest types on LongMemEval. GSM8K dropped 2.0 points and MMLU-Pro 1.7.

## Acknowledgment

- Rules read and accepted by: @WhitehatD, 2026-12-01
