"""Single-GPU GRPO. TRL handles the policy loss. StepLog owns the dual update."""
import argparse
from fractions import Fraction
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch
from datasets import Dataset
from transformers import TrainerCallback, set_seed
from trl import GRPOConfig, GRPOTrainer

from .common import CFG, CONFIG, OUT, fingerprint, read, save, selection
from .model import chat, decoding, load, lora
from .rewards import answer as parse
from .rewards import lagrangian_score, next_price, record, summarize


class StepLog(TrainerCallback):
    def __init__(self, arm, chosen, folder, seed, smoke):
        self.budget = chosen["budget"]
        self.price = CFG["prices"][arm]
        self.adaptive = arm == "adaptive"
        self.folder = folder
        self.signature = dict(arm=arm, selection=chosen, config=fingerprint(CONFIG),
                              data=fingerprint(OUT / "data/train.json"), seed=seed, smoke=smoke)
        self.steps = []
        self.batch = None
        self.previous_seconds = 0.0

    def restore(self, checkpoint):
        data = read(checkpoint / "dual.json")
        if data["signature"] != self.signature:
            raise ValueError("Checkpoint and run configuration differ.")
        self.steps = data["steps"]
        self.previous_seconds = data["elapsed_seconds"]
        if len(self.steps) != read(checkpoint / "trainer_state.json")["global_step"]:
            raise ValueError("Incomplete dual checkpoint.")
        self.price = self.steps[-1]["next_price"]

    def on_step_begin(self, args, state, control, **kwargs):
        self.started = perf_counter()

    def on_step_end(self, args, state, control, optimizer, **kwargs):
        if getattr(optimizer, "step_was_skipped", False):
            raise RuntimeError("Optimizer skipped step. Resume from the last complete checkpoint.")
        if state.global_step != len(self.steps) + 1 or self.batch is None:
            raise RuntimeError("Missing rollout or duplicate optimizer step.")
        row = self.batch
        self.batch = None
        if self.adaptive:
            # Group centering removes the mean. The dual needs the raw rollout mean.
            self.price = next_price(self.price, row["length"], self.budget, CFG["eta"])
        torch.cuda.synchronize()
        row.update(step=state.global_step, next_price=self.price, seconds=perf_counter()-self.started,
                   allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                   reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        self.steps.append(row)
        save(self.folder / "steps.json", self.steps)

    def on_save(self, args, state, control, **kwargs):
        save(self.folder / f"checkpoint-{state.global_step}/dual.json",
             dict(signature=self.signature, steps=self.steps, elapsed_seconds=self.elapsed()))

    def elapsed(self):
        return self.previous_seconds + perf_counter() - self.session_start


class MathTrainer(GRPOTrainer):
    def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        scores = super()._calculate_rewards(inputs, prompts, completions, completion_ids_list)
        if self.model.training:
            rows = [record(ex, completion[0]["content"], ids, self.eos_token_id)
                    for ex, completion, ids in zip(inputs, completions, completion_ids_list, strict=True)]
            if len(rows) != self.args.gradient_accumulation_steps or any(
                r["length"] != len(ids) for r, ids in zip(rows, completion_ids_list)
            ):
                raise RuntimeError("Expected one complete EOS-masked rollout per optimizer step.")
            values = scores[:, 0].tolist()
            g = self.num_generations
            varying = [len(set(values[i:i+g])) > 1 for i in range(0, len(rows), g)]
            metrics = summarize(rows)
            gap = metrics["length"] - self.logbook.budget
            # Replacement makes repeated scoring idempotent. Only on_step_end changes price.
            self.logbook.batch = dict(**metrics, price=self.logbook.price, gap=gap,
                                      violation=max(0, gap), score=mean(values),
                                      varying_groups=mean(varying), prompts=[r["id"] for r in rows[::g]])
        return scores


def train(args):
    chosen = selection()
    folder = OUT / ("smoke" if args.smoke else "runs") / str(args.seed) / args.arm
    if folder.exists() and any(folder.iterdir()) and not args.resume:
        raise ValueError(f"Existing run in {folder}. Resume its checkpoint or use a fresh seed.")
    log = StepLog(args.arm, chosen, folder, args.seed, args.smoke)
    if args.resume:
        if args.resume.resolve().parent != folder.resolve():
            raise ValueError("Resume from a checkpoint in the requested run.")
        log.restore(args.resume)
    set_seed(args.seed)
    model, tok = load()
    examples = [dict(r, prompt=chat(r["prompt"])) for r in read(OUT / "data/train.json")
                if r["difficulty"] in chosen["levels"]]

    def shaped_reward(completions, completion_ids, answer, **kwargs):
        scores = []
        for completion, ids, gold in zip(completions, completion_ids, answer, strict=True):
            correct = int(parse(completion[0]["content"]) == Fraction(gold))
            scores.append(lagrangian_score(correct, len(ids), log.budget, log.price))
        # TRL centers and scales these combined scores within each prompt group.
        return scores

    batch = CFG["groupsize"] * CFG["prompts_per_step"]
    config = GRPOConfig(
        output_dir=str(folder), seed=args.seed, data_seed=args.seed, max_steps=2 if args.smoke else CFG["steps"],
        per_device_train_batch_size=1, gradient_accumulation_steps=batch, generation_batch_size=batch,
        num_generations=CFG["groupsize"], num_iterations=1, max_completion_length=chosen["cap"],
        max_prompt_length=None, loss_type="grpo", scale_rewards="group", epsilon=0.2, beta=0.0,
        mask_truncated_completions=False, use_vllm=False, temperature=1.0, top_p=1.0, top_k=0,
        repetition_penalty=1.0, generation_kwargs=decoding(tok), bf16=True, fp16=False,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=CFG["lr"], lr_scheduler_type="constant", optim="adamw_torch",
        weight_decay=0.0, max_grad_norm=1.0, warmup_steps=0, remove_unused_columns=False,
        report_to="none", logging_steps=1, save_steps=1 if args.smoke else 16,
        save_strategy="steps", eval_strategy="no", dataloader_num_workers=0, use_cpu=False,
    )
    trainer = MathTrainer(model=model, args=config, processing_class=tok, reward_funcs=shaped_reward,
                          train_dataset=Dataset.from_list(examples), peft_config=lora(), callbacks=[log])
    trainer.logbook = log
    if trainer.accelerator.num_processes != 1:
        raise ValueError("The protocol uses one GPU.")
    # A smoke run can pause for a real checkpoint reload while keeping the same scheduler horizon.
    if args.pause_after_one:
        class Pause(TrainerCallback):
            def on_step_end(self, args, state, control, **kwargs):
                control.should_training_stop = True
        trainer.add_callback(Pause())
    torch.cuda.reset_peak_memory_stats()
    log.session_start = perf_counter()
    trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    if args.pause_after_one:
        return
    trainer.save_model(str(folder / "adapter"))
    save(folder / "result.json", dict(**log.signature, seconds=log.elapsed(),
                                     optimizer_steps_seconds=sum(r["seconds"] for r in log.steps),
                                     peak_allocated_mib=max(r["allocated_mib"] for r in log.steps),
                                     peak_reserved_mib=max(r["reserved_mib"] for r in log.steps),
                                     trainer_history=trainer.state.log_history))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=list(CFG["prices"]), required=True)
    p.add_argument("--seed", type=int, default=CFG["seed"])
    p.add_argument("--resume", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--pause-after-one", action="store_true")
    args = p.parse_args()
    if args.pause_after_one and (not args.smoke or args.resume):
        p.error("--pause-after-one is for a new smoke run")
    train(args)

