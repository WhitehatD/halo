# crag-memory

Post-training `thinkingmachines/Inkling-2-Mini` with Halo into a memory-answering model, for the
White Circle Halo Competition (track `ft-inkling`).

The model reads the notes a memory system recalled from earlier sessions and answers a question
about them. The hard cases are the ones current memory benchmarks show models get wrong:

- **multi-session synthesis**: the answer is spread over notes from several sessions;
- **preferences**: what the user likes or asked for, applied to a new request;
- **latest value**: a fact that changed over time, where only the newest value is right;
- **abstention**: the notes do not hold the answer, and the model says so instead of guessing.

## Layout

| Folder | Holds |
|---|---|
| `datagen/` | the generator of synthetic multi-session conversations with known answers |
| `eval/` | the one-command eval, and the generator of fresh test items for the judges |
| `configs/` | Halo training configs (LoRA SFT, then offline GRPO) |
| `docs/` | plan, research notes, writeup drafts |

All training and test data is synthetic. No real user's sessions are used.
