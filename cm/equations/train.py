"""Completion-only LoRA SFT followed by either of two independent GRPO runs."""
import argparse
from pathlib import Path

from datasets import Dataset
from peft import get_peft_model
from transformers import (DataCollatorForSeq2Seq, Trainer, TrainerCallback,
                          TrainingArguments, set_seed)
from trl import GRPOConfig, GRPOTrainer

from cm.common import OUT, fingerprint, read, save
from cm.model import lora
from .corpus import load_corpus
from .model import CAP, MODEL, REVISION, load, prompt
from .rewards import Rewards


def encode(tokenizer, row):
    prefix = tokenizer.encode(prompt(tokenizer, row["question"]), add_special_tokens=False)
    suffix = tokenizer.encode(row["equation"], add_special_tokens=False) + [tokenizer.eos_token_id]
    if len(suffix) > CAP:
        raise ValueError("Reference exceeds the generation budget.")
    return dict(input_ids=prefix + suffix, attention_mask=[1]*(len(prefix)+len(suffix)),
                labels=[-100]*len(prefix) + suffix)


def train(stage, root, seed=42, steps=None, *, data, source=MODEL, cpu=False):
    folder = Path(root) / str(seed) / stage
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Existing run in {folder}. Choose another root or seed.")
    set_seed(seed)
    sft = stage == "sft"
    parent = None if sft else folder.parent / "sft"
    rows = load_corpus(data)["train"]
    if not rows or (not sft and len(rows) < 2):
        raise ValueError("Il faut un exemple train pour le SFT et au moins deux pour GRPO.")
    corpus = fingerprint(data)
    if parent and read(parent / "run.json")["corpus"] != corpus:
        raise ValueError("Le corpus diffère de celui du SFT.")
    model, tok = load(parent, source=source, train=True, cpu=cpu)
    common = dict(
        output_dir=str(folder), seed=seed, data_seed=seed, report_to="none",
        logging_steps=1, save_strategy="no", bf16=not cpu, use_cpu=cpu,
        gradient_checkpointing=not cpu, gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch", per_device_train_batch_size=2, gradient_accumulation_steps=4,
        learning_rate=1e-4 if sft else 5e-6, lr_scheduler_type="constant",
        max_steps=steps or (-1 if sft else 96))
    if sft:
        trainer = Trainer(
            model=get_peft_model(model, lora()), processing_class=tok,
            args=TrainingArguments(**common, num_train_epochs=2),
            train_dataset=Dataset.from_list([encode(tok, row) for row in rows]),
            data_collator=DataCollatorForSeq2Seq(tok, pad_to_multiple_of=8))
    else:
        rewards = Rewards(adaptive=stage == "adaptive")
        batch = common["per_device_train_batch_size"] * common["gradient_accumulation_steps"]

        class DualUpdate(TrainerCallback):
            def on_step_end(self, args, state, control, **kwargs):
                rewards.update(batch)
                save(folder / "rollouts.json", rewards.history)

        trainer = GRPOTrainer(
            model=model, processing_class=tok, reward_funcs=rewards.reward,
            args=GRPOConfig(**common, generation_batch_size=batch, num_generations=4,
                            num_iterations=1, max_prompt_length=None, max_completion_length=CAP,
                            beta=0.0, loss_type="grpo", scale_rewards="group",
                            remove_unused_columns=False),
            train_dataset=Dataset.from_list([dict(equation=row["equation"], answer=row["answer"],
                                                  prompt=prompt(tok, row["question"]))
                                             for row in rows]), callbacks=[DualUpdate()])
    if trainer.accelerator.num_processes != 1:
        raise RuntimeError("Launch one process on one device.")
    result = trainer.train()
    trainer.save_model(str(folder))
    save(folder / "run.json", dict(stage=stage, seed=seed, source=source, corpus=corpus,
                                    revision=REVISION if source == MODEL else None,
                                    steps=result.global_step, metrics=result.metrics,
                                    history=trainer.state.log_history))
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["sft", "grpo", "adaptive"])
    parser.add_argument("--root", type=Path, default=OUT / "equations/runs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    train(**vars(args))
