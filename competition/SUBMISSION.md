# Submission

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-3B-Instruct-2512-BF16
- Best-use tracks: modal, nebius, openrouter
- Team lead: @WhitehatD
- Branch of the public fork that holds the final code: work

## What changed and why

Long-term memory for assistants usually means sending your history to a large model in the cloud. Cortex does it on the device: a 3B model whose 4-bit file is 2 GB, small enough to run on a laptop with llama.cpp. Of the open models at 3B to 4B that I ran through the same test, it is the most accurate one that answers without long thinking. I built it as the memory reader inside [crag](https://crag.sh), my local memory tool for coding agents. The base Ministral 3B gets 38% of LongMemEval wrong, and most of its misses are about dates or about facts that changed over time.

After training it gets 81% of LongMemEval-500 right, up from 62%, which removes 49% of its wrong answers. Knowledge-update questions went from 57% to 90%, and LoCoMo's date questions from 37% to 74%. I ran other small models through the same prompt, date tool and judge. granite-4.2-3b scores 364, Ministral-3-3B-Reasoning 355 and Qwen3-4B-Instruct-2507 347, against 403 for Cortex. Qwen3.5-4B scores 416, ahead of Cortex under this judge, though two of the five judges I compared put Cortex ahead. It is a larger model that thinks for a median of about 2,350 tokens per answer, where Cortex writes about 140. The 4-bit GGUF is 2.0 GB and scored 412 in one run with llama.cpp, so quantizing cost nothing measurable.

The biggest gain came from taking date arithmetic away from the model. When it needs to count days it writes a call like `<date>2023-05-22 - 14 days</date>`, and the harness fills in the result before it continues. Most of the LoCoMo improvement is on date questions.

The training data is synthetic, because real chat logs don't come with correct answers. Each example starts from a timeline of an invented person's life, and the chats are written from that timeline, so I know the right answer to every question before any model answers it. DeepSeek V4.1 Flash and Qwen4-35B-A3B wrote the reasoning the model learns from, and I threw out every answer that didn't match. 20,432 examples are left.

An earlier version learned to say "not in the history" to questions it could answer. To fix that, each training question now comes with a second question about the same chats that asks for something they never mention, so the model sees both cases side by side.

Training is one epoch on one H200 with Halo's SFT script. Afterwards I average the weights with the base at 0.6 (WiSE-FT), which keeps math and general knowledge within about 2 points of the base. All the code is in `crag-memory/`, and Halo itself is unchanged.

## Result

Every number in this file comes from the eval command below and its judge, gpt-oss-120b at reasoning effort medium, which the command serves itself with fixed settings, so a rerun uses the same judge. The base model and Cortex run through the exact same command and settings, date tool included. The table gives means of eval seeds 0, 1 and 2 on one H100.

| | Base | Cortex |
|---|---|---|
| LongMemEval-500, correct | 61.8% | **80.6%** |
| LongMemEval-500, wrong | 38.2% | **19.4%** (49% fewer) |
| LongMemEval, 300 questions never used in development | 66.2% | **83.1%** |
| LongMemEval, 200 questions used to pick checkpoints up to v15 | 55.2% | **76.8%** |
| LongMemEval knowledge-update | 57.3% | **90.2%** |
| LongMemEval temporal reasoning | 46.9% | **74.7%** |
| LoCoMo-1540, correct | 68.8% | **77.3%** |
| LoCoMo temporal | 37.0% | **74.4%** |

Per-seed counts on LongMemEval are 313, 310 and 304 for the base and 404, 400 and 405 for Cortex. On LoCoMo they are 1060, 1059 and 1058 against 1202, 1176 and 1191.

By question type, means of the same three seeds:

| Benchmark and question type | Questions | Base | Cortex |
|---|---|---|---|
| LongMemEval knowledge-update | 78 | 57.3% | **90.2%** |
| LongMemEval temporal reasoning | 133 | 46.9% | **74.7%** |
| LongMemEval multi-session | 133 | 52.6% | **69.2%** |
| LongMemEval single-session preference | 30 | 54.4% | **81.1%** |
| LongMemEval single-session user | 70 | 89.5% | **92.4%** |
| LongMemEval single-session assistant | 56 | 94.6% | 93.5% |
| LoCoMo temporal | 321 | 37.0% | **74.4%** |
| LoCoMo single-hop | 841 | 86.0% | **89.5%** |
| LoCoMo open-domain | 96 | 50.0% | 51.0% |
| LoCoMo multi-hop | 282 | 59.9% | 53.1% |

General ability, lm-evaluation-harness 0.4.13:

| Benchmark | Base | Cortex |
|---|---|---|
| GSM8K 8-shot CoT strict | 85.75 | 83.40 |
| MMLU-Pro 5-shot | 47.61 | 45.34 |
| ARC-Challenge chat | 83.79 | 85.15 |
| IFEval prompt-level strict | 44.55 | 50.83 |

## Choosing the judge

Judges disagree, so I picked the eval command's judge with a rule written down before testing any candidate: the open model that agrees most often with gpt-5.4-mini and DeepSeek V4.1 Flash on the 5,601 saved LongMemEval replies where those two agree. gpt-oss-120b at reasoning effort medium agreed on 98.1%, at effort low on 97.5% and gemma-4-31B-it on 96.0%. Every judge measures a large gain, but the absolute scores move:

| Judge | Base | Cortex | Qwen3.5-4B |
|---|---|---|---|
| gpt-oss-120b, effort medium (used) | 315 | 400 | 416 |
| gpt-oss-120b, effort low | 309 | 393 | 415 |
| gemma-4-31B-it | 323 | 389 | 331 |
| gpt-5.4-mini | 324 | 404 | 396 |
| DeepSeek V4.1 Flash | 315 | 408 | 413 |

These are single runs of LongMemEval-500, the same replies under each judge. Cortex and Qwen3.5-4B are close, and which one leads depends on the judge. All verdicts are in `crag-memory/results/eval-command/judge-selection.jsonl`.

## Contamination

None of the benchmark text is in the training data. The data generators never read LongMemEval or LoCoMo. I did borrow LongMemEval's date format for session headers and roughly its share of unanswerable questions, but no questions, answers or chats. To check, I compared the text of every training example with every question in LongMemEval-500, LoCoMo-1540 and both held-out sets, looking for shared five-word sequences. No training example is a copy of a test item, and the highest overlap score of any pair is 0.0. The check is `crag-memory/eval/contamination.py`, and its output is in `crag-memory/results/contamination.txt`.

LongMemEval did play a part in development. Up to round v15 I used 200 of its 500 questions to decide which checkpoints and data mixes to keep, so those choices were tuned on part of the test set, and the final data still includes examples from those rounds. The examples themselves are synthetic and contain none of LongMemEval's text. The other 300 questions were never used for any decision before the final runs. On those 300 the base scores 66.2% and Cortex 83.1%, a gain of 16.9 points, against 21.7 points (55.2% to 76.8%) on the 200 I developed on. The two parts don't have the same mix of question types, so the gain is the number to compare, not the accuracy.

In v16 and v17 the checkpoint was chosen on my own synthetic test sets of 667 and 457 questions, which the model never trains on, and only then run on LongMemEval and LoCoMo. For v17 that first choice was the 0.8 merge. Its regression check showed GSM8K down 6.8 points, so I also ran the 0.6 merge on GSM8K, MMLU-Pro, ARC and IFEval and then on LongMemEval and LoCoMo. I submitted 0.6 after seeing both merges' benchmark scores. The 0.8 merge scored higher on LongMemEval (414 against 404 of 500, judged by gpt-5.4-mini in that round), so the benchmark argued for the other merge, but the final choice was still made with the full benchmark results in view.

## How to reproduce

```bash
docker run --rm --gpus all --ipc=host -v "$PWD:/w" -w /w --entrypoint python3 public.ecr.aws/whitecircle/halo:vllm-0.32.0 crag-memory/eval/memory_eval.py --model WhitehatD/Ministral-3B-Cortex --bench lme --seed 0 --work /tmp/memory-eval
```

It needs one H100 80 GB and takes about 8 minutes, plus a one-time download of gpt-oss-120b. Pass `--model mistralai/Ministral-3-3B-Instruct-2512-BF16` for the base and `--bench locomo` for LoCoMo. Training: `crag-memory/configs/ministral3-3b-memory-sft-v17.yaml`.

## What it builds on

The base model Ministral-3-3B-Instruct-2512, LongMemEval (Wu et al. 2024) and its judge prompts, LoCoMo (Maharana et al. 2024), Mem0's LoCoMo judge prompt, WiSE-FT (Wortsman et al. 2022), the unanswerable-twin idea of FactGuard (arXiv 2504.05607), UltraChat 200k, GoLongRL for the RL experiments that did not reach the final model, DeepSeek V4.1 Flash and Qwen4-35B-A3B as data generators, vLLM, llama.cpp and lm-evaluation-harness. The full list is `builds_on` in the manifest.

## Limits

LongMemEval's oracle setting gives the reader only the sessions that hold the evidence, so retrieval over a much larger history is not tested. The model is tested in English only. On LoCoMo, multi-hop questions got worse, and most of the gain came from temporal questions. Multi-session questions are now the weakest type on LongMemEval. GSM8K and MMLU-Pro each dropped 2.3 points.

## Acknowledgment

- Rules read and accepted by: @WhitehatD, 2026-12-01
