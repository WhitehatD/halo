# Plan

Cutoff: Dec 10, 11:59 PM CET.

| When | What |
|---|---|
| Dec 2-3 | Synthetic memory conversations with known answers, generated on Nebius Token Factory (Kimi-K3.1-Pro, DeepSeek-V4.1). Lock the held-out test set and the generator that makes fresh test items. Baseline Inkling-2-Mini on it. One Halo training run working end to end on Modal. |
| Dec 4-7 | LoRA SFT / distillation, then offline GRPO on rollouts sampled from the model. |
| Dec 8-9 | Final eval (base vs tuned, 3 seeds), general regression check, model and dataset cards on HuggingFace. |
| Dec 10 | Writeup, public fork, post on X, final_review. |

## Constraints from Halo for Inkling-2-Mini

- LoRA SFT at EP1 on one 96 GB card; rows up to ~9.8k tokens fit, 12.8k runs out of memory.
- No adapter or full weight sync, so no online or environmental GRPO. Offline GRPO needs no server.
- Example config: `examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml`.

## Judging (ft tracks)

35 result on our eval and on fresh items from our generator, 20 usefulness, 20 data and evals,
25 writeup. The judges check training data against the eval for exact and near duplicates, and
run a general regression check.
