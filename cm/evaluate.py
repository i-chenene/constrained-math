"""Sample the base model for calibration or evaluate a saved LoRA adapter."""
import argparse
from itertools import combinations
from statistics import mean
from time import perf_counter

import torch
from peft import PeftModel
from transformers import GenerationConfig, set_seed

from .common import CFG, CONFIG, OUT, fingerprint, read, save, selection
from .model import chat, decoding, load
from .rewards import record, summarize


@torch.inference_mode()
def sample(model, tok, problems, cap, seed):
    set_seed(seed)
    model.eval()
    config = GenerationConfig(max_new_tokens=cap, use_cache=True, **decoding(tok))
    draws = []
    for start in range(0, len(problems), 8):
        batch = problems[start:start + 8]
        texts = [tok.apply_chat_template(chat(r["prompt"]), tokenize=False,
                                         add_generation_prompt=True) for r in batch]
        inputs = tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        ids = model.generate(**inputs, generation_config=config, num_return_sequences=CFG["groupsize"])
        suffixes = ids[:, inputs.input_ids.shape[1]:].tolist()
        for i, suffix in enumerate(suffixes):
            row = batch[i // CFG["groupsize"]]
            text = tok.decode(suffix, skip_special_tokens=True)
            draws.append(record(row, text, suffix, tok.eos_token_id))
    return draws


def reports(rows):
    return {"all": summarize(rows), **{str(d): summarize([r for r in rows if r["difficulty"] == d])
                                      for d in sorted({r["difficulty"] for r in rows})}}


def run_sample(model, tok, problems, cap, seed, folder):
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    rows = sample(model, tok, problems, cap, seed)
    metrics = reports(rows)
    metrics.update(seconds=perf_counter()-start, allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                   reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    save(folder / "draws.json", rows)
    save(folder / "metrics.json", metrics)
    print(folder, metrics["all"], flush=True)
    return rows


def calibrate(model, tok):
    path = OUT / "data/calibration.json"
    problems = read(path)
    folder = OUT / "calibration"
    (folder / "selection.json").unlink(missing_ok=True)
    candidates = []
    for cap in CFG["caps"]:
        rows = run_sample(model, tok, problems, cap, CFG["seed"], folder / str(cap))
        for n in (3, 2, 1):
            for levels in combinations((1, 2, 3), n):
                subset = [r for r in rows if r["difficulty"] in levels]
                metrics = summarize(subset)
                budget = CFG["budget_fraction"] * metrics["length"]
                if (metrics["cap_rate"] < CFG["max_cap_rate"] and metrics["mixed"] >= CFG["min_mixed"]
                        and any(r["correct"] and r["length"] <= budget for r in subset)):
                    candidates.append(dict(cap=cap, levels=levels, budget=budget, metrics=metrics))
    if not candidates:
        raise RuntimeError("No calibration setting passed the registered screening rules.")
    chosen = candidates[0]
    chosen.update(config=fingerprint(CONFIG), data=fingerprint(path))
    save(folder / "selection.json", chosen)
    print(chosen)


def evaluate(args, model, tok):
    chosen = selection()
    problems = [r for r in read(OUT / f"data/{args.split}.json") if r["difficulty"] in chosen["levels"]]
    run = OUT / ("smoke" if args.smoke else "runs") / str(args.seed) / args.arm
    if args.arm != "base":
        manifest = read(run / "result.json")
        if manifest["selection"] != chosen or manifest["config"] != fingerprint(CONFIG):
            raise ValueError("Run and current protocol differ.")
        model = PeftModel.from_pretrained(model, run / "adapter")
    folder = OUT / ("smoke-evaluation" if args.smoke else "evaluation") / str(args.seed) / args.split / args.arm
    rows = run_sample(model, tok, problems, chosen["cap"], args.seed, folder)
    result = read(folder / "metrics.json")
    gap = mean(r["length"] for r in rows) - chosen["budget"]
    result.update(gap=gap, violation=max(0, gap), selection=chosen)
    save(folder / "metrics.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["calibrate", "evaluate"])
    parser.add_argument("--arm", choices=["base", *CFG["prices"]], default="base")
    parser.add_argument("--seed", type=int, default=CFG["seed"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    args = parser.parse_args()
    model, tokenizer = load()
    if args.action == "calibrate":
        calibrate(model, tokenizer)
    else:
        evaluate(args, model, tokenizer)

