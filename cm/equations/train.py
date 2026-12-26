"""Completion-only LoRA SFT followed by independent GRPO runs."""
import argparse
import json
import math
import random
from pathlib import Path

import torch
from datasets import Dataset
from peft import get_peft_model
from transformers import (DataCollatorForSeq2Seq, Trainer, TrainerCallback,
                          TrainingArguments, set_seed)
from trl import GRPOConfig, GRPOTrainer

from cm.common import OUT, fingerprint, read, save
from cm.model import lora
from .algebra import score
from .corpus import load_corpus
from .model import CAP, MODEL, REVISION, load, prompt
from .rewards import Rewards


def training_prompt(tok, row):
    return prompt(tok, row["question"], row.get("domain"), row.get("variables"))


def encode(tokenizer, row):
    prefix = tokenizer.encode(training_prompt(tokenizer, row), add_special_tokens=False)
    suffix = tokenizer.encode(row["equation"], add_special_tokens=False) + [tokenizer.eos_token_id]
    if len(suffix) > CAP:
        raise ValueError("Reference exceeds the generation budget.")
    return dict(input_ids=prefix + suffix, attention_mask=[1]*(len(prefix)+len(suffix)),
                labels=[-100]*len(prefix) + suffix)


@torch.inference_mode()
def constraint_sample(model, tok, rows, config, size, seed):
    """Estimate c under the updated policy on fresh, uniformly sampled prompts."""
    examples = random.Random(seed).choices(rows, k=size)
    prompts = [training_prompt(tok, r) for r in examples]
    inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
    training = model.training
    try:
        model.eval()
        # Keep the extra generations off the primal RNG stream.
        with torch.random.fork_rng(devices=[] if model.device.type == "cpu" else [model.device]):
            torch.random.default_generator.manual_seed(seed)
            if model.device.type == "cuda":
                torch.cuda.manual_seed(seed)
            ids = model.generate(**inputs, generation_config=config, disable_compile=True)
    finally:
        model.train(training)
    texts = tok.batch_decode(ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return [score(text, r["equation"], r["answer"], r["alternatives"], r.get("domain"))
            for text, r in zip(texts, examples, strict=True)]


def train(stage, root, seed=42, steps=None, *, data, source=MODEL, cpu=False,
          weight=0.25, eta=0.05, beta=0.04, supervise_form=False):
    folder = Path(root) / str(seed) / stage
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("The KL coefficient must be finite and nonnegative.")
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Existing run in {folder}. Choose another root or seed.")
    set_seed(seed)
    sft = stage == "sft"
    parent = None if sft else folder.parent / "sft"
    rows = load_corpus(data)["train"]
    if not rows or (not sft and len(rows) < 2):
        raise ValueError("Il faut un exemple train pour le SFT et au moins deux pour GRPO.")
    corpus = fingerprint(data)
    if parent:
        supervised = read(parent / "run.json")
        if supervised["corpus"] != corpus:
            raise ValueError("Le corpus diffère de celui du SFT.")
        source = supervised["source"]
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
        rewards = Rewards(stage, weight=weight, eta=eta, supervise_form=supervise_form)
        batch = common["per_device_train_batch_size"] * common["gradient_accumulation_steps"]

        class DualUpdate(TrainerCallback):
            def on_step_end(self, args, state, control, optimizer, **kwargs):
                if getattr(optimizer, "step_was_skipped", False):
                    raise RuntimeError("Skipped optimizer step, dual update aborted.")
                post = None
                if rewards.eta:
                    post = constraint_sample(trainer.model, tok, rows, trainer.generation_config,
                                             batch, seed + 1_000_000 + state.global_step)
                rewards.update(batch, post_step=post)
                save(folder / "rollouts.json", rewards.history)

        trainer = GRPOTrainer(
            model=model, processing_class=tok, reward_funcs=rewards.reward, peft_config=lora(),
            args=GRPOConfig(**common, generation_batch_size=batch, num_generations=rewards.group_size,
                            num_iterations=1, max_prompt_length=None, max_completion_length=CAP,
                            beta=beta, loss_type="grpo", scale_rewards="group",
                            temperature=1.0, top_p=1.0, top_k=0,
                            remove_unused_columns=False),
            train_dataset=Dataset.from_list([dict(equation=row["equation"], answer=str(row["answer"]),
                                                  domain_json=json.dumps(row.get("domain")),
                                                  alternatives=row["alternatives"],
                                                  prompt=training_prompt(tok, row))
                                             for row in rows]), callbacks=[DualUpdate()])
    if trainer.accelerator.num_processes != 1:
        raise RuntimeError("Launch one process on one device.")
    result = trainer.train()
    trainer.save_model(str(folder))
    save(folder / "run.json", dict(stage=stage, seed=seed, source=source, corpus=corpus,
                                    options=dict(weight=weight, eta=eta, beta=beta, steps=steps,
                                                 supervise_form=supervise_form),
                                    reference=None if sft else "sft", beta=None if sft else beta,
                                    reward=None if sft else rewards.config,
                                    revision=REVISION if source == MODEL else None,
                                    steps=result.global_step, metrics=result.metrics,
                                    history=trainer.state.log_history))
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["sft", "grpo", "fixed", "adaptive"])
    parser.add_argument("--weight", type=float, default=0.25)
    parser.add_argument("--eta", type=float, default=0.05)
    parser.add_argument("--beta", type=float, default=0.04)
    parser.add_argument("--supervise-form", action="store_true",
                        help="Replace the setup constraint with annotated form agreement.")
    parser.add_argument("--root", type=Path, default=OUT / "equations/runs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    train(**vars(args))
