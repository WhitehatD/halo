"""DPO on v17's own stop/continue decisions (datagen/build_stop_pairs.py), as LoRA on every language linear layer.

The prompt is rendered exactly as the reader sees it mid-reply: the chat with the date rule, then the assistant prefix
continued (vLLM's continue_final_message). Chosen and rejected are the token ids of the two next actions, so the loss
falls only on the decision. Halo's DPO trainer takes the id columns as they are; the reference is v17 itself (the
adapter disabled).

    python train_stop_dpo.py <config.yaml> --pairs <dir with train.jsonl, validation.jsonl> --output-dir <dir>
"""

import argparse
import json
import math
import sys
from pathlib import Path

from datetool import with_rule

TOKEN_COLUMNS = ("prompt_ids", "chosen_ids", "rejected_ids")


def tokenize(tokenizer, pair: dict, max_length: int) -> dict | None:
    """Token ids for one pair, or None when it does not fit max_length."""
    messages = with_rule(pair["messages"])
    if pair["prefix"]:
        turns = [*messages, {"role": "assistant", "content": pair["prefix"]}]
        prompt = tokenizer.apply_chat_template(turns, continue_final_message=True, add_generation_prompt=False)
    else:
        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    if not isinstance(prompt, list):
        prompt = prompt["input_ids"]
    eos = tokenizer.eos_token_id
    row = {"prompt_ids": prompt}
    for side in ("chosen", "rejected"):
        text = pair[side]
        ids = tokenizer.encode(text, add_special_tokens=False)
        if "<date>" not in text:
            ids.append(eos)  # a finish ends the turn; a call ends at </date>, where the tool takes over
        row[f"{side}_ids"] = ids
    if row["chosen_ids"] == row["rejected_ids"]:
        return None
    if len(prompt) + max(len(row["chosen_ids"]), len(row["rejected_ids"])) > max_length:
        return None
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("config", type=Path)
    parser.add_argument("--pairs", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args, overrides = parser.parse_known_args()

    import halo  # noqa: PLC0415, F401 - Halo's import-time defaults come before TRL
    # isort: split
    from datasets import Dataset  # noqa: PLC0415
    from trl import DPOConfig  # noqa: PLC0415

    from halo.configs.parallelism_arguments import ParallelismArguments  # noqa: PLC0415
    from halo.configs.preference import DPOScriptArguments  # noqa: PLC0415
    from halo.configs.script_arguments import ModelArguments  # noqa: PLC0415
    from halo.entrypoints.model_setup import apply_text_path_padding_side, load_preference_models  # noqa: PLC0415
    from halo.entrypoints.script import (  # noqa: PLC0415
        configure_balancing_and_build_callbacks,
        distributed_trainer_kwargs,
        init_training_script,
        parse_script_args,
        run_trainer,
    )
    from halo.trainers.preference.dpo import DistributedDPOTrainer  # noqa: PLC0415

    sys.argv[1:] = [str(args.config), f"--output_dir={args.output_dir}", *overrides]
    script_args, config, model_args, dist_args = parse_script_args(
        DPOScriptArguments, DPOConfig, ModelArguments, ParallelismArguments
    )
    context = init_training_script(script_args, config, model_args, dist_args, script_prefix="stop-dpo",
                                   trainer_cls=DistributedDPOTrainer)
    models = load_preference_models(context, config, model_args, script_args, vlm_run=False, method="DPO")
    if models.peft_config is None or models.ref_model is not None:
        raise RuntimeError("expected a LoRA policy whose disabled adapter is the v17 reference")
    tokenizer = models.tokenizer
    apply_text_path_padding_side(tokenizer, False)

    splits, counts = {}, {}
    for name in ("train", "validation"):
        pairs = [json.loads(line) for line in (args.pairs / f"{name}.jsonl").open(encoding="utf-8")]
        rows = [r for r in (tokenize(tokenizer, p, config.max_length) for p in pairs) if r is not None]
        counts[name] = {"pairs": len(pairs), "kept": len(rows)}
        splits[name] = Dataset.from_list(rows)
    print(json.dumps({"tokenized": counts}), flush=True)  # noqa: T201

    trainer = DistributedDPOTrainer(
        model=models.model,
        args=config,
        ref_model=None,
        train_dataset=splits["train"],
        eval_dataset=splits["validation"],
        processing_class=models.processing_class,
        peft_config=models.peft_config,
        callbacks=configure_balancing_and_build_callbacks(script_args, config, models.model, context),
        **distributed_trainer_kwargs(script_args, context.parallelism_config, dataset_presharded=False),
    )
    before = trainer.evaluate()
    run_trainer(trainer, context, method_name="Stop DPO")
    after = trainer.evaluate()
    losses = [e["loss"] for e in trainer.state.log_history if "loss" in e]
    if not losses or not all(map(math.isfinite, losses)):
        raise RuntimeError("non-finite or missing training loss")
    trainer.save_model(str(args.output_dir / "adapter"))  # collective: Halo gathers FSDP2 shards
    if not trainer.is_world_process_zero():
        return
    receipt = {"tokenized": counts, "steps": trainer.state.global_step, "first_losses": losses[:10],
               "last_losses": losses[-10:], "eval_before": before, "eval_after": after}
    (args.output_dir / "completed.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt), flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
