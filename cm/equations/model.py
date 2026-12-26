"""Shared prompt, model loading and greedy decoding for SFT and GRPO."""
from pathlib import Path

from cm.common import read

MODEL = "Qwen/Qwen2.5-Math-7B-Instruct"
REVISION = "ef9926d75ab1d54532f6a30dd5e760355eb9aa4d"
CAP = 128


def prompt(tokenizer, question, domain=None, variables=None, *, mode="guided"):
    if mode not in ("guided", "unguided"):
        raise ValueError(f"Unknown prompt mode: {mode}")
    instruction = (
        "Traduis le problème en une seule équation en x. x représente la quantité "
        "demandée, entière strictement positive. Conserve les opérations de l'énoncé. "
        "Utilise uniquement les chiffres, x, +, -, *, /, (, ) et =. "
        "Écris les multiplications avec *. Ne résous pas l'équation. Aucun commentaire.\n"
    )
    if domain or mode == "unguided":
        instruction = (
            "Traduis le problème en équations ou inéquations. Sépare les relations par ; "
            "et utilise =, <, <=, >, >=, +, -, *, /, ^2 et le point décimal. "
            "Ne résous pas le problème. Aucun commentaire.\n"
        )
        if mode == "guided":
            names = ", ".join(f"{key} ({(variables or {}).get(key, key)}, {domain[key]})"
                              for key in sorted(domain))
            instruction += f"Inconnues et domaines : {names}.\n"
        else:
            instruction += "Choisis les inconnues nécessaires. Utilise une lettre par inconnue.\n"
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": instruction + question}],
        tokenize=False, add_generation_prompt=True)


def load(adapter=None, *, source=MODEL, train=False, cpu=False):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    if adapter:
        adapter = Path(adapter)
        run = read(adapter / "run.json")
        source = run["source"]
    if not cpu and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("CUDA BF16 requis pour le modèle. La démo sans adaptateur utilise le CPU.")
    revision = REVISION if source == MODEL else None
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    tokenizer.model_input_names = ["input_ids", "attention_mask"]
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right" if train and not adapter else "left"
    model = AutoModelForCausalLM.from_pretrained(
        source, revision=revision, dtype=torch.float32 if cpu else torch.bfloat16,
        attn_implementation="sdpa")
    model.generation_config = GenerationConfig(
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    if adapter:
        # TRL disables the active LoRA to compute reference log-probabilities.
        # Merge SFT first so that disabling LoRA recovers the *SFT* policy.
        if run["stage"] == "sft" or run.get("reference") == "sft":
            parent = adapter if run["stage"] == "sft" else adapter.parent / "sft"
            model = PeftModel.from_pretrained(model, str(parent)).merge_and_unload()
            # PEFT 0.17 leaves metadata behind after removing all LoRA layers.
            if "peft_config" in vars(model):
                del model.peft_config
        if run["stage"] != "sft":
            model = PeftModel.from_pretrained(model, str(adapter), is_trainable=train)
    return model.to("cpu" if cpu else "cuda"), tokenizer


def predictor(adapter, *, source=MODEL, cpu=False, mode="guided"):
    import torch

    model, tokenizer = load(adapter, source=source, cpu=cpu)
    model.eval()

    @torch.inference_mode()
    def predict(question, domain=None, variables=None):
        inputs = tokenizer(prompt(tokenizer, question, domain, variables, mode=mode), add_special_tokens=False,
                           return_tensors="pt").to(model.device)
        ids = model.generate(**inputs, max_new_tokens=CAP, do_sample=False)
        return tokenizer.decode(ids[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

    return predict
